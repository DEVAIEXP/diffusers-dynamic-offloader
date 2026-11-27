from __future__ import annotations

import contextlib
import json
import math
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers.hooks.hooks import HookRegistry, ModelHook

from .metrics import DynamicOffloadMetrics

_DEFAULT_TARGET_MODULE_CLASSES = (nn.Linear, nn.Embedding)
VMM_EXECUTION_UNIT_LEVELS = ("block", "block_child")
_DYNAMIC_OFFLOAD_HOOK = "dynamic_offload"
_DDO_ENV_PREFIX = "DDO_"
_PIN_MEMORY_ERRORS = (RuntimeError, getattr(torch, "AcceleratorError", RuntimeError))
_DEFAULT_ALWAYS_RESIDENT_MODULE_PATTERNS = (
    r"(^|\.)(proj_in|time_embed|prompt_adaln|norm_out|proj_out)(\.|$)",
)
_AUTO_BUDGET_DISABLED = "off"
_AUTO_BUDGET_BALANCED = "balanced"
_DYNAMIC_OFFLOAD_PLAN_CACHE: dict[tuple[Any, ...], "DynamicOffloadState"] = {}
_DYNAMIC_OFFLOAD_PLAN_CACHE_LOCK = threading.Lock()
_DYNAMIC_OFFLOAD_PINNED_TENSOR_CACHE: dict[tuple[Any, ...], torch.Tensor] = {}
_DYNAMIC_OFFLOAD_PINNED_TENSOR_CACHE_LOCK = threading.Lock()


def dynamic_offload_env_value(name: str, default: str = "", environ: Mapping[str, str] | None = None) -> str:
    env = os.environ if environ is None else environ
    return env.get(name, default)


def is_wsl_environment() -> bool:
    if os.name == "nt":
        return False
    try:
        release = os.uname().release.lower()
    except AttributeError:
        release = ""
    if "microsoft" in release or "wsl" in release:
        return True
    try:
        version = Path("/proc/version").read_text(encoding="utf-8", errors="ignore").lower()
    except OSError:
        return False
    return "microsoft" in version or "wsl" in version


def get_available_system_ram_gb() -> float:
    try:
        import psutil
    except ImportError:
        psutil = None
    if psutil is not None:
        try:
            return psutil.virtual_memory().available / 1024**3
        except Exception:
            pass

    if os.name == "nt":
        try:
            import ctypes

            class MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            status = MemoryStatusEx()
            status.dwLength = ctypes.sizeof(MemoryStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return status.ullAvailPhys / 1024**3
        except Exception:
            return 0.0
    else:
        try:
            page_size = os.sysconf("SC_PAGE_SIZE")
            available_pages = os.sysconf("SC_AVPHYS_PAGES")
            return page_size * available_pages / 1024**3
        except (AttributeError, OSError, ValueError):
            return 0.0

    return 0.0


def get_cuda_total_vram_gb(device: str | torch.device = "cuda:0") -> float:
    if not torch.cuda.is_available():
        return 0.0
    try:
        return torch.cuda.get_device_properties(device).total_memory / 1024**3
    except Exception:
        return 0.0


def purge_windows_standby_cache() -> dict[str, Any]:
    """Purge the Windows standby page list using NtSetSystemInformation.

    This mirrors tools such as EmptyStandbyList while keeping the behavior optional
    and explicit. The caller must run with a token that can enable
    SeProfileSingleProcessPrivilege.
    """
    if os.name != "nt":
        raise RuntimeError("Windows standby cache purge is only available on Windows.")

    import ctypes
    from ctypes import wintypes

    system_memory_list_information = 80
    memory_purge_standby_list = 4
    token_adjust_privileges = 0x0020
    token_query = 0x0008
    se_privilege_enabled = 0x00000002
    error_not_all_assigned = 1300

    class LUID(ctypes.Structure):
        _fields_ = [("LowPart", wintypes.DWORD), ("HighPart", wintypes.LONG)]

    class TOKEN_PRIVILEGES(ctypes.Structure):
        _fields_ = [
            ("PrivilegeCount", wintypes.DWORD),
            ("Luid", LUID),
            ("Attributes", wintypes.DWORD),
        ]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
    ntdll = ctypes.WinDLL("ntdll")

    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL

    advapi32.OpenProcessToken.argtypes = [wintypes.HANDLE, wintypes.DWORD, ctypes.POINTER(wintypes.HANDLE)]
    advapi32.OpenProcessToken.restype = wintypes.BOOL
    advapi32.LookupPrivilegeValueW.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR, ctypes.POINTER(LUID)]
    advapi32.LookupPrivilegeValueW.restype = wintypes.BOOL
    advapi32.AdjustTokenPrivileges.argtypes = [
        wintypes.HANDLE,
        wintypes.BOOL,
        ctypes.POINTER(TOKEN_PRIVILEGES),
        wintypes.DWORD,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    advapi32.AdjustTokenPrivileges.restype = wintypes.BOOL

    ntdll.NtSetSystemInformation.argtypes = [wintypes.ULONG, ctypes.c_void_p, wintypes.ULONG]
    ntdll.NtSetSystemInformation.restype = wintypes.LONG

    token = wintypes.HANDLE()
    process = kernel32.GetCurrentProcess()
    if not advapi32.OpenProcessToken(process, token_adjust_privileges | token_query, ctypes.byref(token)):
        raise ctypes.WinError(ctypes.get_last_error())

    try:
        luid = LUID()
        if not advapi32.LookupPrivilegeValueW(None, "SeProfileSingleProcessPrivilege", ctypes.byref(luid)):
            raise ctypes.WinError(ctypes.get_last_error())

        privileges = TOKEN_PRIVILEGES(1, luid, se_privilege_enabled)
        ctypes.set_last_error(0)
        if not advapi32.AdjustTokenPrivileges(token, False, ctypes.byref(privileges), 0, None, None):
            raise ctypes.WinError(ctypes.get_last_error())
        last_error = ctypes.get_last_error()
        if last_error == error_not_all_assigned:
            raise PermissionError("SeProfileSingleProcessPrivilege is not assigned to this process token.")
    finally:
        kernel32.CloseHandle(token)

    command = ctypes.c_int(memory_purge_standby_list)
    status = ntdll.NtSetSystemInformation(
        system_memory_list_information,
        ctypes.byref(command),
        ctypes.sizeof(command),
    )
    if status != 0:
        raise OSError(f"NtSetSystemInformation failed with NTSTATUS 0x{status & 0xFFFFFFFF:08X}")

    return {
        "system_information_class": system_memory_list_information,
        "command": memory_purge_standby_list,
        "privilege": "SeProfileSingleProcessPrivilege",
    }


def purge_windows_standby_cache_event(record_event, event_name: str, *, print_message: bool = True) -> dict[str, Any]:
    event_t0 = time.time()
    result = purge_windows_standby_cache()
    if record_event is not None:
        record_event(event_name, time.time() - event_t0, **result)
    if print_message:
        print(f"  [windows-memory] {event_name}: standby cache purge requested", flush=True)
    return result


def maybe_purge_windows_standby_cache(
    settings_or_phase: "DynamicOffloadSettings | str | None" = None,
    phase: str | None = None,
    *,
    settings: "DynamicOffloadSettings | None" = None,
    preset: str = "auto",
    execution_device: str | torch.device = "cuda:0",
    offload_device: str | torch.device = "cpu",
    running_on_wsl: bool | None = None,
    record_event: Any | None = None,
    event_name: str | None = None,
    default: str = "0",
    print_message: bool = True,
    ignore_errors: bool = True,
    environ: Mapping[str, str] | None = None,
    enabled: bool | None = None,
) -> dict[str, Any]:
    """Purge Windows standby cache when preset/env enables it for a lifecycle phase.

    Call either `maybe_purge_windows_standby_cache(settings, "before_run")` or
    `maybe_purge_windows_standby_cache("before_run", preset="auto")`. It is a
    no-op outside Windows, so runners can call the same lifecycle hook on every
    platform while DDO decides whether a purge is useful.
    ``enabled=None`` inherits environment/preset policy; an explicit boolean
    overrides it without modifying process-global environment variables.
    """
    resolved_settings = settings
    resolved_phase = phase
    if isinstance(settings_or_phase, str):
        resolved_phase = settings_or_phase if resolved_phase is None else resolved_phase
    elif settings_or_phase is not None and resolved_settings is None:
        resolved_settings = settings_or_phase

    if resolved_phase is None:
        raise TypeError("phase is required")

    if resolved_settings is None:
        resolved_settings = load_dynamic_offload_settings_from_env(
            execution_device=execution_device,
            offload_device=offload_device,
            running_on_wsl=running_on_wsl,
            environ=environ,
            default_preset=preset,
        )

    key = "DDO_PURGE_WINDOWS_STANDBY_" + resolved_phase.strip().upper()
    enabled = resolved_settings.preset_bool(key, default, environ) if enabled is None else enabled
    if not enabled:
        return {"purged": False, "reason": "disabled", "phase": resolved_phase}
    if os.name != "nt":
        return {"purged": False, "reason": "non_windows", "phase": resolved_phase}

    resolved_event_name = event_name or key.lower().removeprefix("ddo_")
    try:
        result = purge_windows_standby_cache_event(record_event, resolved_event_name, print_message=print_message)
    except Exception as exc:
        if not ignore_errors:
            raise
        result = {"purged": False, "reason": exc.__class__.__name__, "phase": resolved_phase, "error": str(exc)}
        if record_event is not None:
            record_event(resolved_event_name, 0.0, **result)
        if print_message:
            print(f"  [windows-memory] {resolved_event_name}: standby cache purge skipped ({exc})", flush=True)
        return result
    result.update({"purged": True, "phase": resolved_phase})
    return result

_DYNAMIC_OFFLOAD_PRESET_VALUES: dict[str, dict[str, str]] = {
    "off": {
        "DDO_EXECUTION_MODE": "plan",
        "DDO_PLAN": "0",
    },
    "diffusers_leaf_offload_compat": {
        "DDO_RUNNER_TEXT_ENCODER_GROUP_OFFLOAD": "1",
        "DDO_RUNNER_TEXT_ENCODER_OFFLOAD_TYPE": "leaf_level",
        "DDO_RUNNER_TEXT_ENCODER_OFFLOAD_STREAM": "1",
        "DDO_RUNNER_TEXT_ENCODER_DYNAMIC_OFFLOAD": "0",
        "DDO_RUNNER_TRANSFORMER_MEMORY_MANAGER": "off",
        "DDO_RUNNER_TRANSFORMER_GROUP_OFFLOAD": "1",
        "DDO_RUNNER_TRANSFORMER_OFFLOAD_TYPE": "leaf_level",
        "DDO_RUNNER_TRANSFORMER_OFFLOAD_STREAM": "1",
        "DDO_RUNNER_TRANSFORMER_OFFLOAD_RECORD_STREAM": "1",
        "DDO_RUNNER_TRANSFORMER_OFFLOAD_LOW_CPU_MEM_USAGE": "1",
        "DDO_RUNNER_ATTENTION_BACKEND": "native",
        "DDO_EXECUTION_MODE": "plan",
        "DDO_PLAN": "0",
        "DDO_RUNNER_PRE_VAE_CLEANUP_REPEATS": "1",
    },
    "diffusers_offload_compat": {
        "DDO_RUNNER_TEXT_ENCODER_GROUP_OFFLOAD": "1",
        "DDO_RUNNER_TEXT_ENCODER_OFFLOAD_TYPE": "leaf_level",
        "DDO_RUNNER_TEXT_ENCODER_OFFLOAD_STREAM": "1",
        "DDO_RUNNER_TEXT_ENCODER_DYNAMIC_OFFLOAD": "0",
        "DDO_RUNNER_TRANSFORMER_MEMORY_MANAGER": "off",
        "DDO_RUNNER_TRANSFORMER_GROUP_OFFLOAD": "1",
        "DDO_RUNNER_TRANSFORMER_OFFLOAD_TYPE": "block_level",
        "DDO_RUNNER_TRANSFORMER_OFFLOAD_STREAM": "1",
        "DDO_RUNNER_TRANSFORMER_OFFLOAD_RECORD_STREAM": "1",
        "DDO_RUNNER_TRANSFORMER_OFFLOAD_LOW_CPU_MEM_USAGE": "1",
        "DDO_RUNNER_TRANSFORMER_NUM_BLOCKS_PER_GROUP": "1",
        "DDO_RUNNER_ATTENTION_BACKEND": "native",
        "DDO_EXECUTION_MODE": "plan",
        "DDO_PLAN": "0",
        "DDO_RUNNER_PRE_VAE_CLEANUP_REPEATS": "1",
    },
    "one_shot_fast": {
        "DDO_RUNNER_TEXT_ENCODER_GROUP_OFFLOAD": "1",
        "DDO_RUNNER_TEXT_ENCODER_OFFLOAD_TYPE": "leaf_level",
        "DDO_RUNNER_TEXT_ENCODER_OFFLOAD_STREAM": "1",
        "DDO_RUNNER_TEXT_ENCODER_DYNAMIC_OFFLOAD": "0",
        "DDO_RUNNER_TRANSFORMER_MEMORY_MANAGER": "off",
        "DDO_RUNNER_TRANSFORMER_GROUP_OFFLOAD": "0",
        "DDO_RUNNER_ATTENTION_BACKEND": "native",
        "DDO_EXECUTION_MODE": "linear_runtime",
        "DDO_PIN_CPU_MEMORY": "1",
        "DDO_ALLOW_PIN_MEMORY_FALLBACK": "1",
        "DDO_PIN_CPU_WORKERS": "4",
        "DDO_AUTO_BUDGET_POLICY": "balanced",
        "DDO_MAX_RESIDENT_MODULE_BUDGET_GB": "0",
        "DDO_SYSTEM_RAM_HEADROOM_GB": "8",
        "DDO_RESIDENT_MODULE_BUDGET_GB": "0",
        "DDO_RESIDENT_MODULE_PATTERNS": "auto",
        "DDO_RESIDENT_MODULE_SELECTION": "spread",
        "DDO_SMALL_TENSOR_THRESHOLD_KB": "1024",
        "DDO_RUNNER_PRE_VAE_CLEANUP_REPEATS": "1",
    },
    "wsl_compat": {
        "DDO_RUNNER_TEXT_ENCODER_GROUP_OFFLOAD": "1",
        "DDO_RUNNER_TEXT_ENCODER_OFFLOAD_TYPE": "leaf_level",
        "DDO_RUNNER_TEXT_ENCODER_OFFLOAD_STREAM": "0",
        "DDO_RUNNER_TRANSFORMER_MEMORY_MANAGER": "off",
        "DDO_RUNNER_TRANSFORMER_GROUP_OFFLOAD": "0",
        "DDO_RUNNER_ATTENTION_BACKEND": "native",
        "DDO_EXECUTION_MODE": "linear_runtime",
        "DDO_PIN_CPU_MEMORY": "0",
        "DDO_ALLOW_PIN_MEMORY_FALLBACK": "1",
        "DDO_DISABLE_PIN_ON_WSL": "1",
        "DDO_PIN_CPU_WORKERS": "1",
        "DDO_AUTO_BUDGET_POLICY": "off",
        "DDO_RESIDENT_MODULE_BUDGET_GB": "6",
        "DDO_RESIDENT_MODULE_PATTERNS": "auto",
        "DDO_RESIDENT_MODULE_SELECTION": "spread",
        "DDO_SMALL_TENSOR_THRESHOLD_KB": "1024",
        "DDO_RUNNER_PRE_VAE_CLEANUP_REPEATS": "3",
    },
    "warm_process": {
        "DDO_RUNNER_TEXT_ENCODER_GROUP_OFFLOAD": "1",
        "DDO_RUNNER_TEXT_ENCODER_OFFLOAD_TYPE": "leaf_level",
        "DDO_RUNNER_TEXT_ENCODER_OFFLOAD_STREAM": "1",
        "DDO_RUNNER_TEXT_ENCODER_DYNAMIC_OFFLOAD": "0",
        "DDO_RUNNER_GENERATION_REPEATS": "2",
        "DDO_RUNNER_TRANSFORMER_MEMORY_MANAGER": "off",
        "DDO_RUNNER_TRANSFORMER_GROUP_OFFLOAD": "0",
        "DDO_RUNNER_ATTENTION_BACKEND": "native",
        "DDO_EXECUTION_MODE": "linear_runtime",
        "DDO_PIN_CPU_MEMORY": "1",
        "DDO_ALLOW_PIN_MEMORY_FALLBACK": "1",
        "DDO_PIN_CPU_WORKERS": "4",
        "DDO_CACHE_PINNED_WEIGHTS": "1",
        "DDO_AUTO_BUDGET_POLICY": "off",
        "DDO_RESIDENT_MODULE_BUDGET_GB": "6",
        "DDO_RESIDENT_MODULE_PATTERNS": "auto",
        "DDO_RESIDENT_MODULE_SELECTION": "spread",
        "DDO_SMALL_TENSOR_THRESHOLD_KB": "1024",
    },
    "low_ram_safe": {
        "DDO_RUNNER_TEXT_ENCODER_GROUP_OFFLOAD": "1",
        "DDO_RUNNER_TEXT_ENCODER_OFFLOAD_TYPE": "leaf_level",
        "DDO_RUNNER_TEXT_ENCODER_OFFLOAD_STREAM": "0",
        "DDO_RUNNER_TEXT_ENCODER_DYNAMIC_OFFLOAD": "0",
        "DDO_RUNNER_TRANSFORMER_MEMORY_MANAGER": "off",
        "DDO_RUNNER_TRANSFORMER_GROUP_OFFLOAD": "0",
        "DDO_RUNNER_ATTENTION_BACKEND": "native",
        "DDO_EXECUTION_MODE": "linear_runtime",
        "DDO_PIN_CPU_MEMORY": "0",
        "DDO_ALLOW_PIN_MEMORY_FALLBACK": "1",
        "DDO_PIN_CPU_WORKERS": "1",
        "DDO_AUTO_BUDGET_POLICY": "off",
        "DDO_RESIDENT_MODULE_BUDGET_GB": "3",
        "DDO_RESIDENT_MODULE_PATTERNS": "auto",
        "DDO_RESIDENT_MODULE_SELECTION": "spread",
        "DDO_SMALL_TENSOR_THRESHOLD_KB": "1024",
    },
}


DDO_PRESETS = _DYNAMIC_OFFLOAD_PRESET_VALUES

# Component routing is independent of transformer residency/planner defaults.
_VAE_LEAF_POLICY = {
    "ROUTE": "diffusers_group_offload", "OFFLOAD_TYPE": "leaf_level",
    "OFFLOAD_STREAM": "0", "OFFLOAD_LOW_CPU_MEM_USAGE": "0",
}
_PRESET_COMPONENT_POLICIES = {
    "one_shot_fast": {"vae": _VAE_LEAF_POLICY},
    "low_ram_safe": {"vae": _VAE_LEAF_POLICY},
    "vmm_fast": {"vae": _VAE_LEAF_POLICY},
    # Preserve the historical staged-host resident VAE for unvalidated presets.
    "warm_process": {"vae": {"ROUTE": "none"}},
    "wsl_compat": {"vae": {"ROUTE": "none"}},
    "nvme_baseline": {"vae": {"ROUTE": "none"}},
}


def get_dynamic_offload_presets() -> dict[str, dict[str, str]]:
    return {preset_name: dict(values) for preset_name, values in DDO_PRESETS.items()}


def format_dynamic_offload_presets(*, default_preset: str = "auto", running_on_wsl: bool | None = None) -> str:
    resolved_default = resolve_dynamic_offload_preset(default_preset, running_on_wsl=running_on_wsl)
    lines = [
        "DDO presets",
        f"  {default_preset} -> {resolved_default}",
    ]
    for preset_name in sorted(DDO_PRESETS):
        lines.append(f"\n{preset_name}")
        preset_values = DDO_PRESETS[preset_name]
        if not preset_values:
            lines.append("  <no preset values>")
            continue
        for key in sorted(preset_values):
            lines.append(f"  {key}={preset_values[key]}")
    return "\n".join(lines)


def resolve_dynamic_offload_preset(requested_preset: str, *, running_on_wsl: bool | None = None) -> str:
    requested_preset = requested_preset.strip().lower()
    if requested_preset != "auto":
        if requested_preset and requested_preset not in DDO_PRESETS:
            valid_presets = ", ".join(["auto", *sorted(DDO_PRESETS)])
            raise ValueError(
                f"Invalid DDO_PRESET={requested_preset!r}. "
                f"Valid values: {valid_presets}"
            )
        return requested_preset

    return "one_shot_fast"


def dynamic_offload_preset_env_value(
    name: str,
    default: str = "",
    *,
    requested_preset: str = "",
    effective_preset: str | None = None,
    running_on_wsl: bool | None = None,
    environ: Mapping[str, str] | None = None,
) -> str:
    env = os.environ if environ is None else environ
    if name in env:
        return env[name]

    preset_name = effective_preset
    if preset_name is None:
        preset_name = resolve_dynamic_offload_preset(requested_preset, running_on_wsl=running_on_wsl)
    if not preset_name:
        return default

    # Native backend presets do not inherit linear planner/lifecycle defaults.
    # Explicit environment overrides above still apply to shared helpers.
    if preset_name in {"vmm_fast", "nvme_baseline"}:
        return default

    preset_values = DDO_PRESETS[preset_name]
    return preset_values.get(name, default)


def _parse_bool_value(value: str) -> bool:
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _parse_pattern_list_value(value: str) -> tuple[str, ...]:
    return tuple(item.strip() for item in re.split(r"[;,]", value) if item.strip())


def _native_source_cache_transport_config(
    staging_bytes: int, slot_mb: int, slots: int, host_cache_gb: float, *, native_transport: bool = False,
    source_cache_gb: float = 0.0, source_registered_gb: float = 0.0
) -> dict[str, int]:
    """Resolve a total native ring capacity, independently of cache admission.

    Cache opt-in also selects the native ring. Explicit native transport allows
    cache-off controls to use the same ring without allocating PyTorch staging.
    """
    if not math.isfinite(source_cache_gb) or source_cache_gb < 0 or source_cache_gb > 32:
        raise ValueError("native model source cache must be finite and between 0 and 32 GiB")
    if not math.isfinite(source_registered_gb) or source_registered_gb < 0 or source_registered_gb > source_cache_gb:
        raise ValueError("native source registration ceiling must be finite, non-negative and <= retained capacity")
    model_windows = source_cache_gb > 0
    if model_windows and (slot_mb or slots):
        raise ValueError("choose model source-cache GiB or legacy cache slots, not both")
    if model_windows:
        slot_mb = 64
        slots = math.ceil(source_cache_gb * 1024 / slot_mb)
    cache_requested = bool(slot_mb or slots)
    if not cache_requested and not native_transport:
        return {}
    if cache_requested and (slot_mb <= 0 or slots <= 0):
        raise ValueError("vmm_fast native source cache requires positive slot MB and slot count together")
    if cache_requested and host_cache_gb:
        raise ValueError("vmm_fast native source cache cannot share the unaccounted CPU weight registry")
    if staging_bytes <= 0:
        raise ValueError("vmm_fast native transport requires positive staging bytes")
    cache_slot_bytes = slot_mb * 1024**2
    window_bytes = min(64 * 1024**2, staging_bytes)
    staging_slots = (staging_bytes + window_bytes - 1) // window_bytes
    process_limit_bytes = window_bytes * staging_slots + cache_slot_bytes * slots
    if not cache_requested and staging_bytes > 2 * 1024**3:
        raise ValueError("native ring total capacity must be <=2 GiB")
    if (cache_slot_bytes > 64 * 1024**2
            or cache_slot_bytes * slots > (32 * 1024**3 if model_windows else 128 * 1024**2)
            or (cache_requested and process_limit_bytes > (40 * 1024**3 if model_windows else 1024**3))):
        raise ValueError(
            "vmm_fast native source cache requires slot <=64 MiB, cache <=128 MiB "
            "and registered staging + cache <=1 GiB"
        )
    transport = {
        "native_transport_slot_size_bytes": window_bytes,
        "native_transport_slots": staging_slots,
    }
    if not cache_requested:
        return transport
    config = {
        **transport,
        "native_source_cache_slot_bytes": cache_slot_bytes,
        "native_source_cache_slots": slots,
        "native_source_cache_process_limit_bytes": process_limit_bytes,
    }
    if model_windows:
        config["native_source_cache_model_windows"] = True
        if source_registered_gb:
            registered_bytes = int(source_registered_gb * 1024**3)
            if registered_bytes < cache_slot_bytes or registered_bytes % cache_slot_bytes:
                raise ValueError("native source registration ceiling must cover whole 64 MiB segments")
            config["native_source_cache_registered_limit_bytes"] = registered_bytes
    return config


class _PresetResidentModuleBudget(float):
    """Carry preset provenance through dataclass copies until budget resolution."""


@dataclass(frozen=True)
class DynamicOffloadConfig:
    """Configuration for the experimental dynamic offload planner/runtime."""

    execution_device: str | torch.device = "cuda:0"
    offload_device: str | torch.device = "cpu"
    target_module_classes: tuple[type[nn.Module], ...] = _DEFAULT_TARGET_MODULE_CLASSES
    skip_modules_pattern: tuple[str, ...] = ()
    always_resident_modules_pattern: tuple[str, ...] = ()
    small_tensor_threshold_bytes: int = 16 * 1024
    execution_mode: str = "plan"
    linear_runtime_strategy: str = "functional"
    linear_convolution_offload: bool = False
    # Opt-in: in linear_runtime, place parameters/buffers of non-target modules
    # that exceed the small-tensor threshold on the execution device. Without
    # it they stay on the offload device and are only reported.
    resident_unmanaged_parameters: bool = False
    vmm_resident_weight_budget_gb: float = 0.0
    vmm_staging_buffer_gb: float = 0.625
    vmm_windows_file_read_chunk_mb: int = 2
    vmm_virtual_host_transport: bool = False
    # Explicitly use native registered-host windows with or without source
    # retention. The staging budget is total capacity, not capacity per slot.
    vmm_native_transport: bool = False
    vmm_source_cache_gb: float = 0.0
    vmm_source_registered_gb: float = 0.0
    vmm_module_pattern: str = r".*"
    # Experimental full-component ownership; never changes the default route.
    vmm_component_tensor_ownership: bool = False
    vmm_float8_weight_only: bool = False
    vmm_execution_auxiliary_ownership: bool = False
    vmm_component_buffer_limit_mb: int = 1
    vmm_page_mb: int = 0
    # Execution unit granularity of vmm_fast_runtime: "block" fences each
    # outermost ModuleList item, "block_child" its direct children (smaller
    # execution slots, leaving device memory for activations).
    vmm_execution_unit_level: str = "block_child"
    # Source-only native read dispatcher for the persistent source cache. True
    # uses it when the native build provides it; False uses direct ring reads.
    vmm_source_dispatcher: bool = True
    # VMM residency profile: device-budget margin kept free when a profile build
    # recommends the residency budget. Without an explicit budget and without
    # a saved profile, vmm_fast_runtime runs at the structural floor.
    vmm_profile_margin_gb: float = 0.25
    # Two-build calibration: keep the hardware ceiling only when the steady
    # forward speedup per extra GiB reaches this fraction of the floor forward
    # time (0.02 = 2 % per GiB); otherwise keep the structural floor. Extra
    # residency also removes headroom for phases outside the measured region
    # (decode, other processes), so small gains keep the floor.
    vmm_profile_min_gain_per_gib: float = 0.02
    vmm_dxgi_local_headroom_gb: float = 0.0
    vmm_execution_backing_reclaim: bool = False
    vmm_dxgi_shared_headroom_gb: float = 0.0
    vmm_dxgi_system_headroom_gb: float = 0.0
    # Optional persistent cache of existing CPU source pages registered with
    # CUDA.  It never allocates CUDA managed memory.  Pages beyond this budget
    # retain the bounded checkpoint-file transport.
    vmm_host_cache_gb: float = 0.0
    # Experimental native retained-source cache. Zero slots preserve the
    # configured staging route; local cache and aggregate process caps
    # are validated separately before constructing the arena.
    vmm_native_source_cache_slot_mb: int = 0
    vmm_native_source_cache_slots: int = 0
    vmm_pin_source_weights: bool = False
    vmm_fault_fallback: bool = False
    pin_cpu_memory: bool = False
    allow_pin_memory_fallback: bool = True
    pin_cpu_workers: int = 1
    cache_plan: bool = True
    cache_pinned_weights: bool = False
    pinned_weight_cache_namespace: str = ""
    auto_budget_policy: str = _AUTO_BUDGET_DISABLED
    max_resident_module_budget_gb: float = 6.0
    auto_vram_headroom_gb: float = 0.0
    profile_vram_headroom_gb: float = 1.0
    profile_name: str = ""
    build_profile: bool = False
    auto_full_pin_min_model_to_vram_ratio: float = 4.0
    # Internal transfer value populated by DynamicOffloadProfileSession.  It is
    # deliberately not an environment setting: callers use a stored capacity
    # profile or the explicit resident_module_budget_gb override instead.
    profile_resident_module_budget_gb: float = 0.0
    _profile_budget_applied: bool = False
    # Internal transfer values of a saved VMM residency profile, used to fit
    # its budget to the device budget observed when the arena is attached.
    _profile_floor_bytes: int | None = None
    _profile_non_weight_peak_bytes: int | None = None
    max_pin_weight_budget_gb: float = 0.0
    available_system_ram_gb: float = 0.0
    system_ram_headroom_gb: float = 6.0
    pin_weight_budget_gb: float = 0.0
    pin_weight_budget_ratio: float = 0.0
    pin_weight_selection: str = "spread"
    resident_module_budget_gb: float = 0.0
    resident_module_patterns: tuple[str, ...] = ()
    resident_module_selection: str = "spread"
    load_safetensors_backend: str = ""
    verbose: bool = False
    show_recovery_warns: bool = False
    show_profile: bool = True

    def __post_init__(self):
        if type(self.show_recovery_warns) is not bool:
            raise ValueError("show_recovery_warns must be a boolean")
        if type(self.resident_unmanaged_parameters) is not bool:
            raise ValueError("resident_unmanaged_parameters must be a boolean")
        if self.resident_unmanaged_parameters and self.execution_mode != "linear_runtime":
            raise ValueError("resident_unmanaged_parameters is only available in linear_runtime")
        if self.linear_convolution_offload:
            if self.execution_mode != "linear_runtime":
                raise ValueError("Convolution offload is only available in linear_runtime")
            targets = self.target_module_classes + tuple(
                kind for kind in (nn.Conv1d, nn.Conv2d, nn.Conv3d) if kind not in self.target_module_classes
            )
            object.__setattr__(self, "target_module_classes", targets)


@dataclass(frozen=True)
class DynamicOffloadSettings:
    """Environment-derived dynamic offload settings plus the resolved runtime config."""

    requested_preset: str
    effective_preset: str
    enabled: bool
    plan: bool
    config: DynamicOffloadConfig
    requested_pin_cpu_memory: bool
    effective_pin_cpu_memory: bool
    disable_pin_on_wsl: bool
    running_on_wsl: bool
    component_policies: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    # Opt-in: preset/environment component policies also match by name family
    # (text_encoder*, *vae, any other component as the denoiser).
    component_policy_patterns: bool = False

    @property
    def execution_mode(self) -> str:
        return self.config.execution_mode

    def preset_value(self, name: str, default: str = "", environ: Mapping[str, str] | None = None) -> str:
        return dynamic_offload_preset_env_value(
            name,
            default,
            requested_preset=self.requested_preset,
            effective_preset=self.effective_preset,
            running_on_wsl=self.running_on_wsl,
            environ=environ,
        )

    def preset_bool(self, name: str, default: str = "0", environ: Mapping[str, str] | None = None) -> bool:
        return _parse_bool_value(self.preset_value(name, default, environ))

    def as_metrics(self) -> dict[str, Any]:
        config = self.config
        return {
            "dynamic_offload_requested_preset": self.requested_preset or None,
            "dynamic_offload_effective_preset": self.effective_preset or None,
            "dynamic_offload_execution_mode": config.execution_mode,
            "dynamic_offload_linear_runtime_strategy": config.linear_runtime_strategy,
            "dynamic_offload_vmm_resident_weight_budget_gb": config.vmm_resident_weight_budget_gb,
            "dynamic_offload_vmm_staging_buffer_gb": config.vmm_staging_buffer_gb,
            "dynamic_offload_vmm_windows_file_read_chunk_mb": config.vmm_windows_file_read_chunk_mb,
            "dynamic_offload_vmm_virtual_host_transport": config.vmm_virtual_host_transport,
            "dynamic_offload_vmm_native_transport": config.vmm_native_transport,
            "dynamic_offload_vmm_source_cache_gb": config.vmm_source_cache_gb,
            "dynamic_offload_vmm_source_registered_gb": config.vmm_source_registered_gb,
            "dynamic_offload_vmm_module_pattern": config.vmm_module_pattern,
            "dynamic_offload_vmm_component_tensor_ownership": config.vmm_component_tensor_ownership,
            "dynamic_offload_vmm_float8_weight_only": config.vmm_float8_weight_only,
            "dynamic_offload_vmm_execution_auxiliary_ownership": config.vmm_execution_auxiliary_ownership,
            "dynamic_offload_vmm_component_buffer_limit_mb": config.vmm_component_buffer_limit_mb,
            "dynamic_offload_vmm_page_mb": config.vmm_page_mb,
            "dynamic_offload_vmm_execution_unit_level": config.vmm_execution_unit_level,
            "dynamic_offload_vmm_source_dispatcher": config.vmm_source_dispatcher,
            "dynamic_offload_vmm_dxgi_local_headroom_gb": config.vmm_dxgi_local_headroom_gb,
            "dynamic_offload_vmm_execution_backing_reclaim": config.vmm_execution_backing_reclaim,
            "dynamic_offload_vmm_dxgi_shared_headroom_gb": config.vmm_dxgi_shared_headroom_gb,
            "dynamic_offload_vmm_dxgi_system_headroom_gb": config.vmm_dxgi_system_headroom_gb,
            "dynamic_offload_vmm_host_cache_gb": config.vmm_host_cache_gb,
            "dynamic_offload_vmm_native_source_cache_slot_mb": config.vmm_native_source_cache_slot_mb,
            "dynamic_offload_vmm_native_source_cache_slots": config.vmm_native_source_cache_slots,
            "dynamic_offload_vmm_pin_source_weights": config.vmm_pin_source_weights,
            "dynamic_offload_vmm_fault_fallback": config.vmm_fault_fallback,
            "dynamic_offload_pin_cpu_memory": self.requested_pin_cpu_memory,
            "dynamic_offload_effective_pin_cpu_memory": self.effective_pin_cpu_memory,
            "dynamic_offload_allow_pin_memory_fallback": config.allow_pin_memory_fallback,
            "dynamic_offload_disable_pin_on_wsl": self.disable_pin_on_wsl,
            "dynamic_offload_pin_cpu_workers": config.pin_cpu_workers,
            "dynamic_offload_cache_plan": config.cache_plan,
            "dynamic_offload_cache_pinned_weights": config.cache_pinned_weights,
            "dynamic_offload_pinned_weight_cache_namespace": config.pinned_weight_cache_namespace or None,
            "dynamic_offload_auto_budget_policy": config.auto_budget_policy,
            "dynamic_offload_max_resident_module_budget_gb": config.max_resident_module_budget_gb,
            "dynamic_offload_auto_vram_headroom_gb": config.auto_vram_headroom_gb,
            "dynamic_offload_profile_vram_headroom_gb": config.profile_vram_headroom_gb,
            "dynamic_offload_profile_name": config.profile_name or None,
            "dynamic_offload_build_profile": config.build_profile,
            "dynamic_offload_auto_full_pin_min_model_to_vram_ratio": (
                config.auto_full_pin_min_model_to_vram_ratio
            ),
            "dynamic_offload_profile_resident_module_budget_gb": config.profile_resident_module_budget_gb,
            "dynamic_offload_max_pin_weight_budget_gb": config.max_pin_weight_budget_gb,
            "dynamic_offload_available_system_ram_gb": config.available_system_ram_gb,
            "dynamic_offload_system_ram_headroom_gb": config.system_ram_headroom_gb,
            "dynamic_offload_pin_weight_budget_gb": config.pin_weight_budget_gb,
            "dynamic_offload_pin_weight_budget_ratio": config.pin_weight_budget_ratio,
            "dynamic_offload_pin_weight_selection": config.pin_weight_selection,
            "dynamic_offload_small_tensor_threshold_kb": config.small_tensor_threshold_bytes // 1024,
            "dynamic_offload_resident_unmanaged_parameters": config.resident_unmanaged_parameters,
            "dynamic_offload_resident_module_budget_gb": config.resident_module_budget_gb,
            "dynamic_offload_resident_module_patterns": config.resident_module_patterns,
            "dynamic_offload_resident_module_selection": config.resident_module_selection,
            "dynamic_offload_load_safetensors_backend": config.load_safetensors_backend or None,
            "dynamic_offload_show_profile": config.show_profile,
            "dynamic_offload_show_recovery_warns": config.show_recovery_warns,
            "dynamic_offload_component_policies": dict(self.component_policies),
            "dynamic_offload_component_policy_patterns": self.component_policy_patterns,
        }

    @classmethod
    def from_env(cls, **kwargs: Any) -> "DynamicOffloadSettings":
        return load_dynamic_offload_settings_from_env(**kwargs)


def build_dynamic_offload_event_payload(
    settings: DynamicOffloadSettings,
    state: "DynamicOffloadState",
    config: DynamicOffloadConfig | None = None,
) -> dict[str, Any]:
    summary = state.as_dict()
    config = config or settings.config
    return {
        "module_count": summary["module_count"],
        "total_gb": summary["total_gb"],
        "bytes_by_placement": summary["bytes_by_placement"],
        "execution_mode": config.execution_mode,
        "pin_cpu_memory": settings.effective_pin_cpu_memory,
        "allow_pin_memory_fallback": config.allow_pin_memory_fallback,
        "cache_plan": config.cache_plan,
        "cache_pinned_weights": config.cache_pinned_weights,
        "pinned_weight_cache_namespace": config.pinned_weight_cache_namespace or None,
        "load_safetensors_backend": config.load_safetensors_backend or None,
        "auto_budget_policy": config.auto_budget_policy,
        "max_resident_module_budget_gb": config.max_resident_module_budget_gb,
        "auto_full_pin_min_model_to_vram_ratio": config.auto_full_pin_min_model_to_vram_ratio,
        "profile_resident_module_budget_gb": config.profile_resident_module_budget_gb,
        "max_pin_weight_budget_gb": config.max_pin_weight_budget_gb,
        "available_system_ram_gb": config.available_system_ram_gb,
        "system_ram_headroom_gb": config.system_ram_headroom_gb,
        "pin_weight_budget_gb": config.pin_weight_budget_gb,
        "pin_weight_budget_ratio": config.pin_weight_budget_ratio,
        "pin_weight_selection": config.pin_weight_selection,
        "patched_module_count": summary["patched_module_count"],
        "sdnq_parameter_pinning": summary["sdnq_parameter_pinning"],
        "resolved_resident_module_patterns": summary["resolved_resident_module_patterns"],
        "planner_decisions": summary["planner_decisions"],
        "setup_runtime": summary["setup_runtime"],
    }


def detect_quantized_backend_modules(module: nn.Module) -> dict[str, Any]:
    sdnq_module_count = sum(1 for child in module.modules() if _is_sdnq_module(child))
    if not sdnq_module_count:
        return {}
    return {"sdnq_module_count": sdnq_module_count, "sdnq_status": "detected_forward_preserved"}


def _is_sdnq_module(module: nn.Module) -> bool:
    """Recognize both SDNQ storage formats without importing SDNQ itself.

    SDNQ 0.2.x normally exposes ``sdnq_dequantizer`` on a wrapped layer, but
    dynamic checkpoints may instead store an ``SDNQTensor`` directly in its
    ``weight`` parameter.  Both retain ``forward_func`` and require the native
    SDNQ forward, never DDO's dense-linear runtime.
    """
    if not hasattr(module, "forward_func"):
        return False
    if hasattr(module, "sdnq_dequantizer"):
        return True
    return getattr(getattr(module, "weight", None).__class__, "__name__", "") == "SDNQTensor"


@dataclass(frozen=True)
class DynamicOffloadPlanEntry:
    module_name: str
    module_type: str
    tensor_name: str
    shape: tuple[int, ...]
    dtype: str
    device: str
    bytes: int
    placement: str


@dataclass
class DynamicOffloadLoadResult:
    module: nn.Module
    hook: "DynamicOffloadHook | None" = None
    should_move_to_execution_device: bool = True
    _profile: Any = field(default=None, repr=False)

    def inspect_vmm_component(self, *, component="model", buffer_limit_bytes=1024**2) -> DynamicOffloadMetrics:
        """Loaded immutable-source/ownership preflight, without CUDA or attach.

        Returns detached geometry, not an admission/residency decision or proof
        of numerical support. The optional allocator is needed only on request.
        """
        if not isinstance(component, str) or not component.strip():
            raise ValueError("component must be a nonempty string")
        from ddo_vmm_allocator.component_arena_adapter import discover_component_layout

        if getattr(self.module, "_ddo_float8_weight_only_loaded", False):
            from ddo_vmm_allocator.quantized_arena_adapter import discover_float8_component_layout

            layout, _ = discover_float8_component_layout(
                self.module, getattr(self.module, "_ddo_safetensor_slices", None),
                buffer_limit_bytes=buffer_limit_bytes)
        else:
            layout = discover_component_layout(
                self.module, getattr(self.module, "_ddo_safetensor_slices", None),
                buffer_limit_bytes=buffer_limit_bytes,
            )
        return DynamicOffloadMetrics(
            route="vmm_component_preflight", configuration={"component": component},
            setup={**self.metrics_snapshot().as_dict()["setup"],
                   "component_capacity": layout.capacity_snapshot()},
        )

    def metrics_snapshot(self) -> DynamicOffloadMetrics:
        """Loader-source metadata only; no CUDA/device queries or hook inspection."""
        from copy import deepcopy

        return DynamicOffloadMetrics(
            route="model_load",
            setup={"weight_source": deepcopy(getattr(self.module, "_ddo_safetensor_slice_summary", {}))},
        )

    def profile_run(self):
        """Measure and save a calibration; a no-op for ordinary inference."""
        return self._profile.measure() if self._profile is not None else contextlib.nullcontext()


@dataclass
class DynamicOffloadApplyResult:
    module: nn.Module
    hook: "DynamicOffloadHook | None" = None
    settings: DynamicOffloadSettings | None = None
    should_move_to_execution_device: bool = True
    event_payload: dict[str, Any] = field(default_factory=dict)
    route: str = "dynamic_offload"
    _profile: Any = field(default=None, repr=False)

    def detach_auxiliary_cpu_sources(self, *, enabled=False, max_copy_bytes=16 * 1024**2):
        """Opt-in bounded residual CPU source detachment before native inference."""
        from .auxiliary_sources import detach_auxiliary_cpu_sources

        return detach_auxiliary_cpu_sources(self, enabled=enabled, max_copy_bytes=max_copy_bytes)

    def profile_run(self):
        """Measure and save a calibration; a no-op for ordinary inference."""
        return self._profile.measure() if self._profile is not None else contextlib.nullcontext()

    @contextlib.contextmanager
    def cleanup_on_error(self):
        """Unwind an attached component on failure; successful cleanup is unchanged.

        Keep the original exception when native cleanup also fails. Failed
        retirement remains owned by the hook; this does not reset the device,
        force-release views or claim recovery from a poisoned CUDA context.
        """
        try:
            yield self
        except BaseException as error:
            if self.hook is not None:
                try:
                    remove_dynamic_offload(self.module)
                except BaseException as cleanup_error:
                    # add_note is unavailable on Python 3.10. Retain a detached
                    # diagnostic there, without replacing the forward failure.
                    try:
                        note = f"DDO component cleanup also failed: {cleanup_error!r}"
                        if hasattr(error, "add_note"):
                            error.add_note(note)
                        else:
                            error.ddo_cleanup_error = cleanup_error
                    except BaseException:
                        pass  # Even diagnostic failure must not mask the original.
            raise

    def allocation_diagnostics(self, *, enabled=False):
        """Diagnostic-only process scope; disabled mode never inspects native/CUDA."""
        from .allocation_diagnostics import DynamicOffloadAllocationDiagnostics
        native = None
        if enabled:
            store = getattr(self.hook, "_vmm_fast_store", None)
            if store is None:
                raise ValueError("Allocation diagnostics require an active vmm_fast component")
            native = store.native._owner
        return DynamicOffloadAllocationDiagnostics(enabled=enabled, native=native)

    def operator_diagnostics(self, *, enabled=False, module_path=None,
                             invocations=(0, 2), output_dir=None, use_cuda=True):
        """Explicit sampled operator profiler; may synchronize, never a benchmark."""
        from .operator_diagnostics import DynamicOffloadOperatorDiagnostics
        return DynamicOffloadOperatorDiagnostics(enabled=enabled, module=self.module,
            module_path=module_path, invocations=invocations, output_dir=output_dir, use_cuda=use_cuda)

    def execution_timer(self, *, enabled=False, native_units=False, native_capacity=4096,
                        diagnostic_step_wait=False):
        """Opt-in event timing; ordinary inference remains unchanged."""
        from .timing import DynamicOffloadExecutionTimer
        device = self.settings.config.execution_device if self.settings is not None else "cuda"
        factory = None
        if diagnostic_step_wait and not native_units:
            raise ValueError("diagnostic step wait requires native unit timing on vmm_fast")
        if native_units:
            if not isinstance(native_capacity, int) or not 1 <= native_capacity <= 8192:
                raise ValueError("native timeline capacity must be an integer in 1..8192")
            store = getattr(self.hook, "_vmm_fast_store", None)
            if not enabled or store is None:
                raise ValueError("native unit timing requires enabled timing and an active vmm_fast component")
            def factory(stream):
                from ddo_vmm_allocator.timeline import NativeTimeline
                timeline = NativeTimeline(store.native._owner, capacity=native_capacity, stream=stream)
                timeline.units = dict(getattr(store, "_timeline_units", {}))
                store._timeline = timeline
                return timeline, lambda: setattr(store, "_timeline", None)
        return DynamicOffloadExecutionTimer(enabled=enabled, device=device, native_factory=factory,
                                           diagnostic_step_wait=diagnostic_step_wait)

    def metrics_journal(self, directory, *, enabled=False):
        """Create an opt-in public partial-report journal, without CUDA waits."""
        from .metrics_journal import DynamicOffloadMetricsJournal

        return DynamicOffloadMetricsJournal(self, directory, enabled=enabled)

    def metrics_snapshot(self, *, collect_completed=False, execution_timing=None) -> DynamicOffloadMetrics:
        """Return a runner-neutral telemetry snapshot without exposing hook internals."""
        configuration = self.settings.as_metrics() if self.settings is not None else {}
        if "component_policy" in self.event_payload:
            configuration["dynamic_offload_component_policy"] = dict(self.event_payload["component_policy"])
        runtime: dict[str, Any] = {}
        if self.hook is not None:
            if collect_completed:
                runtime["completion_collection"] = self.hook.collect_completed_runtime_resources()
            runtime["state"] = self.hook.state.as_dict()
            if getattr(getattr(self.hook, "config", None), "execution_mode", None) == "vmm_fast_runtime":
                runtime["recovery_notifications"] = {
                    "requested": self.hook.config.show_recovery_warns,
                    "control_available": getattr(self.hook, "_recovery_warns_control_available", None),
                    "scope": "native_library_process",
                }
            vmm_stats = self.hook.vmm_runtime_stats()
            if vmm_stats is not None:
                runtime["vmm"] = vmm_stats
            component_report = getattr(getattr(self.hook, "_vmm_fast_adapter", None), "component_report", None)
            if component_report is not None:
                runtime["component_ownership"] = dict(component_report)
            auxiliary_report = getattr(getattr(self.hook, "_vmm_fast_adapter", None), "auxiliary_report", None)
            if auxiliary_report is not None:
                runtime["execution_auxiliary_ownership"] = dict(auxiliary_report)
        residency = self._profile.residency_report() if self._profile is not None else None
        if residency is not None:
            if self.hook is not None:
                planner = self.hook.state.planner_decisions
                residency["budget_selection"] = planner.get("vmm_resident_weight_budget_source")
                residency["effective_budget_bytes"] = self.hook.vmm_resident_weight_budget_bytes
                check = planner.get("vmm_profile_budget_check")
                if check is not None:
                    residency["budget_check"] = dict(check)
            runtime["vmm_residency_profile"] = residency
        report = DynamicOffloadMetrics(
            route=self.route,
            configuration=configuration,
            setup=self.event_payload,
            runtime=runtime,
        )
        return execution_timing.attach(report) if execution_timing is not None else report


@dataclass
class DiffusersGroupOffloadResult:
    module: nn.Module
    event_payload: dict[str, Any] = field(default_factory=dict)


@dataclass
class DynamicOffloadState:
    entries: list[DynamicOffloadPlanEntry] = field(default_factory=list)
    module_count: int = 0
    total_bytes: int = 0
    bytes_by_placement: dict[str, int] = field(default_factory=dict)
    setup_seconds_by_action: dict[str, float] = field(default_factory=dict)
    setup_bytes_by_action: dict[str, int] = field(default_factory=dict)
    copy_seconds_by_name: dict[str, float] = field(default_factory=dict)
    copy_bytes_by_name: dict[str, int] = field(default_factory=dict)
    copy_calls_by_name: dict[str, int] = field(default_factory=dict)
    patched_module_count: int = 0
    selected_resident_modules: list[str] = field(default_factory=list)
    selected_resident_linear_weights: list[str] = field(default_factory=list)
    selected_pinned_linear_weights: list[str] = field(default_factory=list)
    resolved_resident_module_patterns: list[str] = field(default_factory=list)
    sdnq_pinned_parameter_bytes: int = 0
    sdnq_pinned_parameter_count: int = 0
    sdnq_unpinned_parameter_bytes: int = 0
    sdnq_unpinned_parameter_count: int = 0
    planner_decisions: dict[str, Any] = field(default_factory=dict)

    def clone_for_runtime(self) -> "DynamicOffloadState":
        return DynamicOffloadState(
            entries=list(self.entries),
            module_count=self.module_count,
            total_bytes=self.total_bytes,
            bytes_by_placement=dict(self.bytes_by_placement),
            resolved_resident_module_patterns=list(self.resolved_resident_module_patterns),
            sdnq_pinned_parameter_bytes=self.sdnq_pinned_parameter_bytes,
            sdnq_pinned_parameter_count=self.sdnq_pinned_parameter_count,
            sdnq_unpinned_parameter_bytes=self.sdnq_unpinned_parameter_bytes,
            sdnq_unpinned_parameter_count=self.sdnq_unpinned_parameter_count,
            planner_decisions=dict(self.planner_decisions),
        )

    def add_setup(self, action: str, seconds: float, byte_count: int = 0) -> None:
        self.setup_seconds_by_action[action] = self.setup_seconds_by_action.get(action, 0.0) + seconds
        self.setup_bytes_by_action[action] = self.setup_bytes_by_action.get(action, 0) + byte_count

    def add_copy(self, name: str, seconds: float, byte_count: int) -> None:
        self.copy_seconds_by_name[name] = self.copy_seconds_by_name.get(name, 0.0) + seconds
        self.copy_bytes_by_name[name] = self.copy_bytes_by_name.get(name, 0) + byte_count
        self.copy_calls_by_name[name] = self.copy_calls_by_name.get(name, 0) + 1

    def as_dict(self) -> dict[str, Any]:
        return {
            "module_count": self.module_count,
            "patched_module_count": self.patched_module_count,
            "total_gb": round(self.total_bytes / 1024**3, 4),
            "bytes_by_placement": {
                key: round(value / 1024**3, 4) for key, value in sorted(self.bytes_by_placement.items())
            },
            "setup_runtime": {
                key: {
                    "seconds": round(self.setup_seconds_by_action[key], 4),
                    "gb": round(self.setup_bytes_by_action.get(key, 0) / 1024**3, 4),
                }
                for key in sorted(self.setup_seconds_by_action)
            },
            "copy_runtime": {
                key: {
                    "calls": self.copy_calls_by_name.get(key, 0),
                    "seconds": round(self.copy_seconds_by_name[key], 4),
                    "gb": round(self.copy_bytes_by_name.get(key, 0) / 1024**3, 4),
                }
                for key in sorted(self.copy_seconds_by_name)
            },
            "selected_resident_modules": self.selected_resident_modules,
            "selected_resident_linear_weights": self.selected_resident_linear_weights,
            "selected_pinned_linear_weights": self.selected_pinned_linear_weights,
            "resolved_resident_module_patterns": self.resolved_resident_module_patterns,
            "sdnq_parameter_pinning": {
                "pinned_count": self.sdnq_pinned_parameter_count,
                "pinned_gb": round(self.sdnq_pinned_parameter_bytes / 1024**3, 4),
                "unpinned_count": self.sdnq_unpinned_parameter_count,
                "unpinned_gb": round(self.sdnq_unpinned_parameter_bytes / 1024**3, 4),
            },
            "planner_decisions": self.planner_decisions,
            "entries": [
                {
                    "module_name": entry.module_name,
                    "module_type": entry.module_type,
                    "tensor_name": entry.tensor_name,
                    "shape": list(entry.shape),
                    "dtype": entry.dtype,
                    "device": entry.device,
                    "gb": round(entry.bytes / 1024**3, 6),
                    "placement": entry.placement,
                }
                for entry in self.entries
            ],
        }


class DynamicOffloadHook(ModelHook):
    def __init__(self, config: DynamicOffloadConfig) -> None:
        super().__init__()
        self.config = config
        self.state = DynamicOffloadState()
        self._patched_modules: list[tuple[nn.Module, object]] = []
        self._pin_memory_disabled = False
        self._skip_pin_weights = False
        self._force_full_pin_weights = False
        self._resident_module_names: set[str] = set()
        self._pinned_weight_cache_namespace = ""
        self._sdnq_parameters_seen: set[int] = set()
        self._sdnq_parameters_to_pin: set[int] = set()
        self.execution_device = torch.device(config.execution_device)
        self.offload_device = torch.device(config.offload_device)
        self.execution_mode = config.execution_mode.lower()
        if config.vmm_execution_backing_reclaim:
            if self.execution_mode != "vmm_fast_runtime":
                raise ValueError("execution backing reclaim requires vmm_fast_runtime")
            if sys.platform != "win32":
                raise ValueError("automatic execution backing reclaim requires Windows DXGI")
        self.linear_runtime_strategy = config.linear_runtime_strategy.lower()
        self.vmm_resident_weight_budget_bytes = int(
            max(0.0, float(config.vmm_resident_weight_budget_gb)) * 1024**3
        )
        # Set at VMM attach when a structural floor is computed (see _prepare_vmm_fast_runtime).
        self.vmm_structural_floor_bytes: int | None = None
        self.vmm_staging_buffer_bytes = int(max(0.0, float(config.vmm_staging_buffer_gb)) * 1024**3)
        self._vmm_store = None
        self._vmm_fast_store = None
        self._vmm_fast_adapter = None
        self._vmm_runtime_active = False
        self._vmm_arena = None
        self._vmm_host_registry = None
        self._vmm_file_slices = None
        self._vmm_staging_pool = None
        self._vmm_upload_stream = None
        self._vmm_group_hooks: list[Any] = []
        self._vmm_execution_groups: list[tuple[str, list[tuple[str, nn.Linear]]]] = []
        self._vmm_active_group_leases: dict[str, list[Any]] = {}
        self._vmm_pending_group_leases: dict[str, list[Any]] = {}
        self._vmm_pending_group_events: dict[str, Any] = {}
        self._vmm_prefetch_executor: ThreadPoolExecutor | None = None
        self._vmm_prefetch_futures: dict[str, Any] = {}
        self._vmm_prefetch_lock = threading.RLock()
        if self.linear_runtime_strategy not in {"functional", "swap"}:
            raise ValueError("DynamicOffloadConfig.linear_runtime_strategy must be 'functional' or 'swap'")
        self.pin_cpu_workers = max(1, int(config.pin_cpu_workers))
        self.auto_budget_policy = config.auto_budget_policy.lower()
        if self.auto_budget_policy not in {_AUTO_BUDGET_DISABLED, _AUTO_BUDGET_BALANCED}:
            raise ValueError("DynamicOffloadConfig.auto_budget_policy must be 'off' or 'balanced'")
        self.max_resident_module_budget_bytes = int(max(0.0, float(config.max_resident_module_budget_gb)) * 1024**3)
        self.max_pin_weight_budget_bytes = int(max(0.0, float(config.max_pin_weight_budget_gb)) * 1024**3)
        self.available_system_ram_bytes = int(max(0.0, float(config.available_system_ram_gb)) * 1024**3)
        self.system_ram_headroom_bytes = int(max(0.0, float(config.system_ram_headroom_gb)) * 1024**3)
        self.pin_weight_budget_bytes = int(max(0.0, float(config.pin_weight_budget_gb)) * 1024**3)
        self.pin_weight_selection = config.pin_weight_selection.lower()
        if self.pin_weight_selection not in {"first", "spread", "largest"}:
            raise ValueError("DynamicOffloadConfig.pin_weight_selection must be 'first', 'spread', or 'largest'")
        self.pin_weight_budget_ratio = max(0.0, min(1.0, float(config.pin_weight_budget_ratio)))
        self.resident_module_budget_bytes = int(max(0.0, float(config.resident_module_budget_gb)) * 1024**3)
        self.resident_module_selection = config.resident_module_selection.lower()
        if self.resident_module_selection not in {"first", "spread", "largest"}:
            raise ValueError("DynamicOffloadConfig.resident_module_selection must be 'first', 'spread', or 'largest'")

    def initialize_hook(self, module: nn.Module) -> nn.Module:
        if self.config.vmm_float8_weight_only:
            from .float8_loading import validate_float8_native_config

            validate_float8_native_config(self.config)
            if not getattr(module, "_ddo_float8_weight_only_loaded", False):
                raise ValueError("FP8 native runtime requires the explicit physical-source loader")
        self._pinned_weight_cache_namespace = (
            self.config.pinned_weight_cache_namespace.strip()
            or f"{module.__class__.__module__}.{module.__class__.__qualname__}"
        )
        if self.execution_mode == "vmm_fast_runtime":
            metadata_start = time.perf_counter()
            self.state = build_dynamic_offload_plan(module, self.config)
            self.state.add_setup("vmm_fast_plan_metadata", time.perf_counter() - metadata_start)
        else:
            self.state = build_dynamic_offload_plan(module, self.config)
        if self.execution_mode not in {"plan", "linear_runtime", "sdnq_runtime", "vmm_runtime", "vmm_fast_runtime"}:
            raise ValueError(
                "DynamicOffloadConfig.execution_mode must be 'plan', 'linear_runtime', 'sdnq_runtime', "
                "'vmm_runtime', or 'vmm_fast_runtime'"
            )
        if self.execution_mode == "linear_runtime":
            self._prepare_linear_runtime(module)
        elif self.execution_mode == "sdnq_runtime":
            self._prepare_sdnq_runtime(module)
        elif self.execution_mode == "vmm_runtime":
            self._prepare_vmm_runtime(module)
        elif self.execution_mode == "vmm_fast_runtime":
            self._prepare_vmm_fast_runtime(module)
        if self.config.verbose:
            summary = self.state.as_dict()
            print(
                "  [dynamic-offload] "
                f"mode={self.execution_mode} modules={summary['module_count']} "
                f"patched={summary['patched_module_count']} total_gb={summary['total_gb']:.4f} "
                f"placements={summary['bytes_by_placement']}",
                flush=True,
            )
            if self.config.pin_cpu_memory and self.pin_weight_budget_bytes > 0:
                print(
                    "  [dynamic-offload] warning: partial pinned-memory budgets can be slower than full pinning; "
                    "clear DDO_PIN_WEIGHT_BUDGET_GB "
                    "when benchmarking the fast preset.",
                    flush=True,
                )
            if summary["setup_runtime"]:
                print(f"  [dynamic-offload] setup={summary['setup_runtime']}", flush=True)
        auto_pin_decision = self.state.planner_decisions.get("auto_pin_weight_decision")
        if auto_pin_decision in {"full_pin_zero_resident", "full_pin_residual_vram", "full_pin_profile_resident"}:
            decisions = self.state.planner_decisions
            selected_resident_gb = decisions.get("selected_resident_module_gb", 0.0)
            resident_note = (
                "no extra resident modules"
                if selected_resident_gb <= 0
                else f"{selected_resident_gb:.2f} GiB of resident modules"
            )
            print(
                f"  [dynamic-offload] auto plan: full pinned CPU weights with {resident_note} "
                f"(weights={decisions['candidate_weight_gb']:.2f} GiB, "
                f"usable_ram={decisions['auto_usable_system_ram_gb']:.2f} GiB, "
                f"model_to_vram={decisions['auto_model_to_vram_ratio']:.2f}x).",
                flush=True,
            )
        elif self.auto_budget_policy == _AUTO_BUDGET_BALANCED:
            decisions = self.state.planner_decisions
            print(
                "  [dynamic-offload] auto plan: "
                f"pin={auto_pin_decision or 'not_applicable'}, "
                f"resident_budget={decisions.get('auto_resident_module_budget_gb', 0.0):.2f} GiB, "
                f"pin_budget={decisions.get('auto_pin_weight_budget_gb', 0.0):.2f} GiB.",
                flush=True,
            )
        return module

    def detach_hook(self, module: nn.Module) -> nn.Module:
        if getattr(self, "_linear_convolution_active", 0):
            raise RuntimeError("Cannot detach during an active offloaded convolution")
        self._clear_vmm_execution_groups()
        self._restore_patches()
        self._close_vmm_store(module)
        return module

    def collect_completed_runtime_resources(self) -> dict[str, Any]:
        """Explicit phase-boundary native collection; never changes residency."""
        store = self._vmm_fast_store
        transport = getattr(store, "_native_shard_transport", None)
        cache = getattr(transport, "cache", None)
        if cache is None:
            return {"status": "not_applicable", "blocking": False}
        before = cache.snapshot()["live_tickets"]
        cache.collect_completed()
        after = cache.snapshot()["live_tickets"]
        return {"status": "collected", "blocking": False,
                "tickets_before": before, "tickets_after": after,
                "tickets_retired": before - after}

    def vmm_runtime_stats(self) -> dict[str, int] | None:
        """Return a snapshot of VMM cache activity while the hook is active."""
        if self._vmm_arena is None and self._vmm_fast_store is None:
            return None
        result = {
            "reserved_bytes": 0,
            "resident_bytes": 0,
            "materializations": 0,
            "evictions": 0,
            "copied_bytes": 0,
        }
        if self._vmm_arena is not None:
            arena_stats = self._vmm_arena.stats
            result.update(
                {
                    "arena_reserved_bytes": arena_stats.reserved_bytes,
                    "arena_resident_bytes": arena_stats.resident_bytes,
                    "arena_materializations": arena_stats.materializations,
                    "arena_evictions": arena_stats.evictions,
                    "arena_copied_bytes": arena_stats.copied_bytes,
                    "arena_map_seconds": arena_stats.map_seconds,
                    "arena_direct_dma_seconds": arena_stats.direct_dma_seconds,
                    "arena_staging_seconds": arena_stats.staging_seconds,
                    "arena_file_slice_staging_seconds": arena_stats.file_slice_staging_seconds,
                    "arena_file_slice_bytes": arena_stats.file_slice_bytes,
                    "arena_temporary_fallbacks": arena_stats.temporary_fallbacks,
                    "arena_temporary_bytes": arena_stats.temporary_bytes,
                    "arena_persistent_virtual_views": arena_stats.persistent_virtual_views,
                }
            )
            result["materializations"] += arena_stats.materializations
            result["evictions"] += arena_stats.evictions
            result["copied_bytes"] += arena_stats.copied_bytes
            result["reserved_bytes"] += arena_stats.reserved_bytes
            result["resident_bytes"] += arena_stats.resident_bytes
        if self._vmm_host_registry is not None:
            result["host_cache_registered_bytes"] = self._vmm_host_registry.registered_bytes
            result["host_cache_skipped_bytes"] = self._vmm_host_registry.skipped_bytes
        if self._vmm_fast_store is not None:
            fast_stats = self._vmm_fast_store.runtime_stats()
            result.update({f"fast_{name}": value for name, value in fast_stats.items()})
            result["reserved_bytes"] += fast_stats["virtual_bytes"]
            result["resident_bytes"] += fast_stats["resident_bytes"]
            result["materializations"] += fast_stats["faults"]
            result["copied_bytes"] += fast_stats["upload_bytes"]
        return result

    def vmm_device_memory(self) -> dict[str, int] | None:
        """Windows WDDM local budget and this process's local usage, or None.

        Read-only DXGI query through the native library; no CUDA call. Other
        platforms and failed queries return None (unavailable, not zero).
        """
        store = self._vmm_fast_store
        if store is None or sys.platform != "win32":
            return None
        try:
            info = store._library.windows_memory_info(store._device_ordinal)
        except Exception:
            return None
        return {"local_budget_bytes": info.local_budget_bytes, "local_usage_bytes": info.local_usage_bytes}

    def deinitalize_hook(self, module: nn.Module) -> nn.Module:
        self._clear_vmm_execution_groups()
        self._restore_patches()
        self._close_vmm_store(module)
        return module

    def pre_forward(self, module: nn.Module, *args, **kwargs) -> tuple[tuple[Any, ...], dict[str, Any]]:
        if self.execution_mode == "plan":
            return args, kwargs
        if self.execution_mode == "vmm_runtime" and self._vmm_execution_groups:
            self._schedule_vmm_execution_group(0)
        return (
            tuple(self._move_value_to_execution_device(value, "forward_input") for value in args),
            {
                key: self._move_value_to_execution_device(value, f"forward_input:{key}")
                for key, value in kwargs.items()
            },
        )

    def _restore_patches(self) -> None:
        while self._patched_modules:
            patched_module, original_forward = self._patched_modules.pop()
            patched_module.forward = original_forward
        self._pin_memory_disabled = False
        self._resident_module_names.clear()

    def _move_value_to_execution_device(self, value: Any, name: str) -> Any:
        if isinstance(value, torch.Tensor):
            if value.device == self.execution_device:
                return value
            if value.device.type == "meta":
                return value
            start = time.perf_counter()
            moved = value.to(device=self.execution_device, non_blocking=True)
            self.state.add_copy(name, time.perf_counter() - start, _tensor_size_bytes(moved))
            return moved
        if isinstance(value, tuple):
            return tuple(self._move_value_to_execution_device(item, name) for item in value)
        if isinstance(value, list):
            return [self._move_value_to_execution_device(item, name) for item in value]
        if isinstance(value, dict):
            return {key: self._move_value_to_execution_device(item, f"{name}:{key}") for key, item in value.items()}
        return value

    def _prepare_linear_runtime(self, module: nn.Module) -> None:
        if self.config.linear_convolution_offload:
            from .linear_convolution import validate_convolutions

            validate_convolutions(module, self.config)
            self.state.planner_decisions["linear_convolution_offload"] = True
        skip_patterns = tuple(re.compile(pattern) for pattern in self.config.skip_modules_pattern)
        resident_patterns = tuple(re.compile(pattern) for pattern in self.config.always_resident_modules_pattern)
        if self.state.resolved_resident_module_patterns:
            resident_module_patterns = tuple(
                re.compile(pattern) for pattern in self.state.resolved_resident_module_patterns
            )
        else:
            resident_module_patterns = _resolve_resident_module_patterns(module, self.config)
            self.state.resolved_resident_module_patterns = [pattern.pattern for pattern in resident_module_patterns]
        modules_to_pin: list[tuple[str, nn.Module, int]] = []

        self._apply_auto_budget_policy(module, skip_patterns, resident_patterns, resident_module_patterns)
        if self.config.build_profile:
            self.resident_module_budget_bytes = 0
            resident_patterns = ()
            self.state.planner_decisions["auto_resident_module_budget_gb"] = 0.0
            self.state.planner_decisions["auto_resident_module_decision"] = "profile_calibration"
        if self.state.planner_decisions.get("auto_pin_weight_decision") == "full_pin_zero_resident":
            # A full-pinned, zero-resident plan must not quietly retain the
            # default "always resident" leaves on CUDA.  Besides contradicting
            # the plan label, those leaves consume the activation headroom that
            # this mode is explicitly trying to reserve.  Treat them as normal
            # pinned leaves instead; the runtime still onloads them just in time.
            if resident_patterns:
                self.state.planner_decisions["auto_always_resident_decision"] = "offload_for_zero_resident"
            resident_patterns = ()
            # The automatic budget was calculated before the default resident
            # leaves joined the pin candidates. Select every one of them rather
            # than accidentally leaving that residual unpinned.
            self._force_full_pin_weights = True

        self._move_root_local_tensors_to_device(module)
        if self.resident_module_budget_bytes > 0 and resident_module_patterns:
            start = time.perf_counter()
            selected_bytes = self._select_resident_modules(module, skip_patterns, resident_module_patterns)
            self.state.add_setup("select_resident_modules", time.perf_counter() - start, selected_bytes)
            self.state.planner_decisions["selected_resident_module_gb"] = round(selected_bytes / 1024**3, 4)

        # Large local tensors of modules the linear runtime neither streams nor
        # keeps resident (for example dense convolutions without
        # linear_convolution_offload).
        unmanaged_tensors: list[torch.Tensor] = []
        for module_name, submodule in module.named_modules():
            if module_name == "":
                continue
            if skip_patterns and any(pattern.search(module_name) for pattern in skip_patterns):
                continue
            if self._is_descendant_of_resident_module(module_name):
                continue
            if module_name in self._resident_module_names:
                start = time.perf_counter()
                before = self._move_resident_module_to_execution_device(module_name, submodule)
                self.state.add_setup("resident_budget_modules_to_device", time.perf_counter() - start, before)
                continue

            is_resident_module = bool(
                resident_patterns and any(pattern.search(module_name) for pattern in resident_patterns)
            )
            if is_resident_module:
                start = time.perf_counter()
                before = self._move_resident_module_to_execution_device(module_name, submodule)
                self.state.add_setup("resident_modules_to_device", time.perf_counter() - start, before)
                continue

            if isinstance(submodule, nn.Linear):
                if not self._can_patch_linear(submodule):
                    start = time.perf_counter()
                    moved_bytes = self._move_module_tensors_to_execution_device(submodule)
                    self.state.add_setup(
                        "unsupported_linear_modules_to_device",
                        time.perf_counter() - start,
                        moved_bytes,
                    )
                    unsupported_count = self.state.planner_decisions.get("unsupported_linear_module_count", 0)
                    self.state.planner_decisions["unsupported_linear_module_count"] = unsupported_count + 1
                    continue
                self._move_linear_to_runtime_devices(
                    module_name,
                    submodule,
                    modules_to_pin,
                )
                self._patch_linear(submodule)
            elif self.config.linear_convolution_offload and isinstance(submodule, (nn.Conv1d, nn.Conv2d, nn.Conv3d)):
                self._move_linear_to_runtime_devices(module_name, submodule, modules_to_pin)
                from .linear_convolution import patch_convolution

                patch_convolution(self, submodule)
            elif isinstance(submodule, nn.Embedding):
                self._move_embedding_to_runtime_devices(
                    module_name,
                    submodule,
                    modules_to_pin,
                )
                self._patch_embedding(submodule)
            else:
                self._move_small_local_tensors_to_device(submodule)
                unmanaged_tensors.extend(self._large_local_tensors(submodule))

        self._place_unmanaged_large_tensors(unmanaged_tensors)

        if self.config.pin_cpu_memory and modules_to_pin and not self._skip_pin_weights:
            start = time.perf_counter()
            selected_linears_to_pin = self._select_linear_weights_to_pin(modules_to_pin)
            pinned_bytes = self._pin_linear_weights(selected_linears_to_pin)
            self.state.add_setup("pin_linear_weights", time.perf_counter() - start, pinned_bytes)
        elif self.config.pin_cpu_memory and modules_to_pin:
            self.state.add_setup("pin_linear_weights_skipped", 0.0, 0)

    def _prepare_vmm_runtime(self, module: nn.Module) -> None:
        """Prepare the narrow VMM route for standard immutable dense linears.

        VMM owns only streamed linear weights.  Biases and small tensors follow
        the ordinary DDO placement rules, while quantized/custom forwards stay
        outside this experimental route.
        """
        if self.execution_device.type != "cuda" or self.offload_device.type != "cpu":
            raise ValueError("vmm_runtime requires execution_device='cuda:*' and offload_device='cpu'")
        if self.vmm_resident_weight_budget_bytes <= 0:
            raise ValueError("vmm_runtime requires a positive vmm_resident_weight_budget_gb")
        if self.vmm_staging_buffer_bytes <= 0:
            raise ValueError("vmm_runtime requires a positive vmm_staging_buffer_gb")
        if detect_quantized_backend_modules(module):
            raise ValueError("vmm_runtime supports only standard dense nn.Linear weights, not quantized backends")

        from .vmm_weight_store import PinnedStagingPool, RegisteredHostWeightRegistry, SafetensorSliceRegistry

        self._vmm_runtime_active = True
        self._vmm_staging_pool = PinnedStagingPool(
            self.vmm_staging_buffer_bytes,
            registered_virtual_host=self.config.vmm_virtual_host_transport,
            windows_file_read_chunk_bytes=max(1, int(self.config.vmm_windows_file_read_chunk_mb)) * 1024**2,
        )
        self._vmm_file_slices = getattr(module, "_ddo_safetensor_slices", None)
        if self._vmm_file_slices is not None and not isinstance(self._vmm_file_slices, SafetensorSliceRegistry):
            self._vmm_file_slices = None
        if self._vmm_file_slices is not None:
            self._vmm_prefetch_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ddo-vmm-read")
        file_slice_summary = getattr(module, "_ddo_safetensor_slice_summary", {})
        self._vmm_upload_stream = torch.cuda.Stream(device=self.execution_device)
        host_cache_bytes = int(max(0.0, self.config.vmm_host_cache_gb) * 1024**3)
        self._vmm_host_registry = (
            RegisteredHostWeightRegistry(self.execution_device.index or 0, max_bytes=host_cache_bytes)
            if host_cache_bytes > 0
            else None
        )
        self.state.planner_decisions.update(
            {
                "vmm_runtime": "experimental_dense_linear",
                "vmm_resident_weight_budget_gb": round(self.vmm_resident_weight_budget_bytes / 1024**3, 4),
                "vmm_staging_buffer_gb": round(self.vmm_staging_buffer_bytes / 1024**3, 4),
                "vmm_windows_file_read_chunk_mb": int(self.config.vmm_windows_file_read_chunk_mb),
                "vmm_staging_slots": self._vmm_staging_pool.slots,
                "vmm_virtual_host_transport": self._vmm_staging_pool.uses_registered_virtual_host,
                "vmm_file_slice_transport": self._vmm_file_slices is not None,
                "vmm_file_slice_background_prefetch": self._vmm_file_slices is not None,
                "vmm_fault_fallback": self.config.vmm_fault_fallback,
                "vmm_host_cache_budget_gb": round(host_cache_bytes / 1024**3, 4),
                "vmm_windows_overlapped_file_io": self._vmm_staging_pool.uses_windows_overlapped_file_io,
                "vmm_safetensor_slices_bound": int(file_slice_summary.get("bound", 0)),
                "vmm_safetensor_slices_available": int(file_slice_summary.get("available", 0)),
            }
        )
        skip_patterns = tuple(re.compile(pattern) for pattern in self.config.skip_modules_pattern)
        self._move_root_local_tensors_to_device(module)
        # VMM uploads are issued one execution group at a time.  Keep the
        # immutable CPU sources page-locked so the upload stream can DMA
        # directly from host memory instead of first copying every group from
        # pageable checkpoint storage into the bounded staging pool.  The
        # latter path is safe but is dominated by pageable->pinned copies on
        # Windows/WDDM for large transformer blocks.
        if self.config.vmm_pin_source_weights and not self._pin_memory_disabled:
            start = time.perf_counter()
            pinned_bytes = 0
            for _module_name, submodule in module.named_modules():
                if not isinstance(submodule, nn.Linear):
                    continue
                weight = submodule.weight.data
                if weight.device.type != "cpu" or weight.is_pinned():
                    continue
                try:
                    submodule.weight.data = weight.pin_memory()
                    pinned_bytes += _tensor_size_bytes(submodule.weight)
                except RuntimeError as exc:
                    if not self.config.allow_pin_memory_fallback:
                        raise
                    self._disable_pin_memory("vmm_pin_source_weights_failed", exc)
                    break
            if pinned_bytes:
                self.state.add_setup("vmm_pin_source_weights", time.perf_counter() - start, pinned_bytes)
        if self._vmm_host_registry is not None:
            start = time.perf_counter()
            registered_bytes = 0
            rejected_weights = 0
            for _module_name, submodule in module.named_modules():
                if not isinstance(submodule, nn.Linear) or not self._can_patch_linear(submodule):
                    continue
                weight = submodule.weight.data
                if self._vmm_host_registry.register(weight):
                    registered_bytes += _tensor_size_bytes(weight)
                else:
                    rejected_weights += 1
            self.state.add_setup("vmm_host_cache_registration", time.perf_counter() - start, registered_bytes)
            self.state.planner_decisions["vmm_host_cache_registered_gb"] = round(
                registered_bytes / 1024**3, 4
            )
            self.state.planner_decisions["vmm_host_cache_skipped_weight_count"] = rejected_weights
        self._register_vmm_execution_groups(module)
        for module_name, submodule in module.named_modules():
            if not module_name:
                continue
            if skip_patterns and any(pattern.search(module_name) for pattern in skip_patterns):
                continue
            if isinstance(submodule, nn.Linear):
                in_native_arena = self._vmm_arena is not None and self._vmm_arena.contains_weight(module_name)
                if in_native_arena:
                    if not self._can_patch_linear(submodule):
                        raise ValueError(f"vmm_runtime cannot patch nonstandard dense linear {module_name!r}")
                    if submodule.weight.dtype not in {torch.float16, torch.bfloat16}:
                        raise ValueError(
                            f"vmm_runtime supports only float16/bfloat16 weights; {module_name!r} is {submodule.weight.dtype}"
                        )
                    self._move_linear_to_runtime_devices(module_name, submodule, modules_to_pin=None)
                    self._patch_vmm_linear(module_name, submodule)
                else:
                    self._move_module_tensors_to_execution_device(submodule)
            else:
                self._move_small_local_tensors_to_device(submodule)

    def _recheck_vmm_profile_budget(self, library) -> None:
        """Fit a saved profile budget to the current Windows device budget (read-only query)."""
        from .profiles import recheck_vmm_profile_budget

        device_budget = None
        if sys.platform == "win32":
            try:
                device_budget = int(library.windows_memory_info(self.execution_device.index or 0).local_budget_bytes)
            except Exception:
                device_budget = None
        floors = [value for value in (self.config._profile_floor_bytes,
                                      getattr(self, "vmm_structural_floor_bytes", None))
                  if isinstance(value, int) and value > 0]
        check = recheck_vmm_profile_budget(
            self.vmm_resident_weight_budget_bytes, max(floors) if floors else None,
            self.config._profile_non_weight_peak_bytes, int(self.config.vmm_profile_margin_gb * 1024**3),
            device_budget)
        self.state.planner_decisions["vmm_profile_budget_check"] = check
        if check["applied_bytes"] != self.vmm_resident_weight_budget_bytes:
            print(f"[dynamic-offload] VMM profile budget {check['saved_bytes'] / 1024**3:.3f} GiB -> "
                  f"{check['applied_bytes'] / 1024**3:.3f} GiB ({check['status']}): the device budget is "
                  f"{device_budget / 1024**3:.3f} GiB now.")
            self.vmm_resident_weight_budget_bytes = int(check["applied_bytes"])

    def _vmm_structural_floor_bytes(self, module: nn.Module) -> int:
        """Smallest residency budget the native arena admits for ``module`` (no allocation)."""
        from ddo_vmm_allocator.model_arena_adapter import estimate_execution_slot_bytes
        from .profiles import vmm_structural_floor_bytes

        # Page-aware: native admission page-aligns each slot and needs a free page.
        page = int(self.config.vmm_page_mb) * 1024**2 or None
        if self.config.vmm_component_tensor_ownership:
            from .profiles import vmm_component_structural_floor

            floor, geometry = vmm_component_structural_floor(
                module, getattr(module, "_ddo_safetensor_slices", None),
                float8_weight_only=self.config.vmm_float8_weight_only,
                buffer_limit_bytes=self.config.vmm_component_buffer_limit_mb * 1024**2,
                page_bytes=page)
            self.state.planner_decisions["vmm_structural_floor_geometry"] = geometry
            return floor
        slot = estimate_execution_slot_bytes(module, self.config.vmm_module_pattern)
        if slot <= 0:
            raise ValueError("vmm_fast_runtime found no execution unit to size the structural floor")
        return vmm_structural_floor_bytes(slot, page)

    def _prepare_vmm_fast_runtime(self, module: nn.Module) -> None:
        """Attach the single native model-address arena used by ``vmm_fast``.

        Unlike the protected ``vmm_runtime`` baseline, this route delegates
        individual range faults, signatures, unpin events, and temporary
        fallbacks to the allocator submodule.  DDO only supplies immutable
        checkpoint descriptors, bounded staging, and lifecycle ownership.
        """
        if self.config.vmm_execution_backing_reclaim and sys.platform != "win32":
            raise ValueError("automatic execution backing reclaim requires Windows DXGI")
        resources_start = time.perf_counter()
        if self.execution_device.type != "cuda" or self.offload_device.type != "cpu":
            raise ValueError("vmm_fast_runtime requires execution_device='cuda:*' and offload_device='cpu'")
        if self.vmm_staging_buffer_bytes <= 0:
            raise ValueError("vmm_fast_runtime requires a positive vmm_staging_buffer_gb")
        if not math.isfinite(self.config.vmm_profile_margin_gb) or self.config.vmm_profile_margin_gb < 0:
            raise ValueError("vmm_profile_margin_gb must be finite and non-negative")
        if not math.isfinite(self.config.vmm_profile_min_gain_per_gib) or self.config.vmm_profile_min_gain_per_gib < 0:
            raise ValueError("vmm_profile_min_gain_per_gib must be finite and non-negative")
        if self.config.vmm_page_mb < 0:
            raise ValueError("vmm_fast page size must be non-negative")
        re.compile(self.config.vmm_module_pattern)
        if self.config.vmm_execution_unit_level not in VMM_EXECUTION_UNIT_LEVELS:
            raise ValueError(f"vmm_execution_unit_level must be one of {VMM_EXECUTION_UNIT_LEVELS}")
        try:
            from ddo_vmm_allocator.model_arena_adapter import configure_experimental_execution_unit_level
        except ImportError as error:  # pragma: no cover - same requirement as the attach below.
            raise RuntimeError("vmm_fast_runtime requires ddo-vmm-allocator") from error
        # Unit discovery (auxiliary layout and attachment) reads this setting.
        configure_experimental_execution_unit_level(self.config.vmm_execution_unit_level)
        # The structural floor (two execution slots at this unit level plus arena
        # headroom) sizes a run without a budget and bounds a saved profile budget
        # from below. A profile build records it, so its saved floor is the budget
        # the floor build actually ran at; an explicit budget stays authoritative.
        self.vmm_structural_floor_bytes = None
        if self.vmm_resident_weight_budget_bytes <= 0 or self.config._profile_budget_applied:
            self.vmm_structural_floor_bytes = self._vmm_structural_floor_bytes(module)
            self.state.planner_decisions["vmm_structural_floor_bytes"] = self.vmm_structural_floor_bytes
        if self.vmm_resident_weight_budget_bytes <= 0:
            self.vmm_resident_weight_budget_bytes = self.vmm_structural_floor_bytes
            budget_source = "structural_floor"
        else:
            budget_source = "profile" if self.config._profile_budget_applied else "configured"
            if (self.config._profile_budget_applied
                    and self.vmm_resident_weight_budget_bytes < self.vmm_structural_floor_bytes):
                # A profile saved before its build recorded the attach floor can
                # hold a floor below it (the observed slot capacity was 0); that
                # budget was never measured, so run at the floor the build ran at.
                self.state.planner_decisions["vmm_profile_floor_correction"] = {
                    "saved_bytes": self.vmm_resident_weight_budget_bytes,
                    "applied_bytes": self.vmm_structural_floor_bytes,
                    "reason": "saved_budget_below_structural_floor"}
                print(f"[dynamic-offload] VMM profile budget "
                      f"{self.vmm_resident_weight_budget_bytes / 1024**3:.3f} GiB is below the structural floor "
                      f"{self.vmm_structural_floor_bytes / 1024**3:.3f} GiB; running at the floor "
                      "(rebuild the profile to record it).")
                self.vmm_resident_weight_budget_bytes = self.vmm_structural_floor_bytes
        self.state.planner_decisions["vmm_resident_weight_budget_source"] = budget_source
        if not isinstance(self.config.vmm_source_dispatcher, bool):
            raise ValueError("vmm_source_dispatcher must be a bool")
        from ddo_vmm_allocator.source_cache import configure_source_dispatcher

        # Read when the persistent source cache is created during attachment.
        configure_source_dispatcher(self.config.vmm_source_dispatcher)
        if self.config.vmm_execution_auxiliary_ownership:
            if not self.config.vmm_native_transport or self.config.vmm_component_tensor_ownership:
                raise ValueError("execution auxiliary ownership requires native transport without component ownership")
            from ddo_vmm_allocator.execution_auxiliary import discover_execution_auxiliary_layout

            discover_execution_auxiliary_layout(module, self.config.vmm_module_pattern,
                                                getattr(module, "_ddo_safetensor_slices", None),
                                                small_tensor_threshold_bytes=self.config.small_tensor_threshold_bytes)
        if self.config.vmm_component_tensor_ownership:
            if not self.config.vmm_native_transport or self.config.vmm_module_pattern != ".*":
                raise ValueError("component ownership requires native transport and full-component selection")
            if type(self.config.vmm_component_buffer_limit_mb) is not int or self.config.vmm_component_buffer_limit_mb < 0:
                raise ValueError("component buffer limit must be a non-negative integer MiB")
            if self.config.vmm_float8_weight_only:
                from ddo_vmm_allocator.quantized_arena_adapter import discover_float8_component_layout

                discover_float8_component_layout(
                    module, getattr(module, "_ddo_safetensor_slices", None),
                    buffer_limit_bytes=self.config.vmm_component_buffer_limit_mb * 1024**2)
            else:
                from ddo_vmm_allocator.component_arena_adapter import discover_component_layout

                discover_component_layout(
                    module, getattr(module, "_ddo_safetensor_slices", None),
                    buffer_limit_bytes=self.config.vmm_component_buffer_limit_mb * 1024**2,
                )
        if detect_quantized_backend_modules(module) and not self.config.vmm_float8_weight_only:
            raise ValueError("vmm_fast_runtime supports only standard dense nn.Linear weights, not quantized backends")

        cache_slot_mb = int(self.config.vmm_native_source_cache_slot_mb)
        cache_slots = int(self.config.vmm_native_source_cache_slots)
        native_transport_kwargs = _native_source_cache_transport_config(
            self.vmm_staging_buffer_bytes, cache_slot_mb, cache_slots, self.config.vmm_host_cache_gb,
            native_transport=self.config.vmm_native_transport,
            source_cache_gb=self.config.vmm_source_cache_gb,
            source_registered_gb=self.config.vmm_source_registered_gb,
        )

        from .vmm_model_arena import _load_native_allocator
        from .vmm_weight_store import PinnedStagingPool, SafetensorSliceRegistry

        library, _arena_type = _load_native_allocator(None)
        notification_control = getattr(library, "set_recovery_warns", None)
        self._recovery_warns_control_available = (
            bool(notification_control(self.config.show_recovery_warns)) if callable(notification_control) else False
        )
        if budget_source == "profile":
            self._recheck_vmm_profile_budget(library)
        headrooms = (self.config.vmm_dxgi_local_headroom_gb, self.config.vmm_dxgi_shared_headroom_gb,
                     self.config.vmm_dxgi_system_headroom_gb)
        if any(not math.isfinite(value) or value < 0 for value in headrooms):
            raise ValueError("native DXGI headrooms must be finite and non-negative")
        if any(headrooms):
            library.set_dxgi_budget_guard(
                device_ordinal=self.execution_device.index or 0,
                local_reserve_bytes=int(headrooms[0] * 1024**3),
                shared_reserve_bytes=int(headrooms[1] * 1024**3),
                system_reserve_bytes=int(headrooms[2] * 1024**3),
            )
        try:
            from ddo_vmm_allocator.model_arena_adapter import attach_model_linear_modules
        except ImportError as error:  # pragma: no cover - source fallback is covered by _load_native_allocator.
            raise RuntimeError(
                "vmm_fast_runtime requires ddo-vmm-allocator. Install the submodule package or run from the DDO source tree."
            ) from error

        self._vmm_file_slices = getattr(module, "_ddo_safetensor_slices", None)
        if self._vmm_file_slices is not None and not isinstance(self._vmm_file_slices, SafetensorSliceRegistry):
            self._vmm_file_slices = None
        if native_transport_kwargs:
            self._vmm_staging_pool = None
        else:
            self._vmm_staging_pool = PinnedStagingPool(
                self.vmm_staging_buffer_bytes,
                registered_virtual_host=self.config.vmm_virtual_host_transport,
                windows_file_read_chunk_bytes=max(1, int(self.config.vmm_windows_file_read_chunk_mb)) * 1024**2,
            )
        file_slice_summary = getattr(module, "_ddo_safetensor_slice_summary", {})
        self.state.add_setup("vmm_fast_native_resources", time.perf_counter() - resources_start)
        start = time.perf_counter()
        ownership_kwargs = dict(
            module_pattern=self.config.vmm_module_pattern,
            component_tensor_ownership=self.config.vmm_component_tensor_ownership,
            execution_auxiliary_ownership=self.config.vmm_execution_auxiliary_ownership,
            execution_auxiliary_small_tensor_threshold_bytes=self.config.small_tensor_threshold_bytes,
            component_buffer_limit_bytes=self.config.vmm_component_buffer_limit_mb * 1024**2)
        if self.config.vmm_float8_weight_only:
            from ddo_vmm_allocator.quantized_arena_adapter import attach_float8_component_parameters

            attach_model_linear_modules = attach_float8_component_parameters
            ownership_kwargs = dict(component_buffer_limit_bytes=self.config.vmm_component_buffer_limit_mb * 1024**2)
        report, store = attach_model_linear_modules(
            module,
            library,
            page_size_bytes=int(self.config.vmm_page_mb) * 1024**2,
            resident_budget_bytes=self.vmm_resident_weight_budget_bytes,
            device_ordinal=self.execution_device.index or 0,
            staging_pool=self._vmm_staging_pool,
            file_slices=self._vmm_file_slices,
            host_cache_bytes=int(max(0.0, self.config.vmm_host_cache_gb) * 1024**3),
            **ownership_kwargs,
            **native_transport_kwargs,
        )
        self._vmm_fast_store = store
        self._vmm_fast_adapter = report.adapter
        if self.config.vmm_execution_backing_reclaim:
            try:
                buffer = getattr(store, "execution_buffer", None)
                pool = getattr(buffer, "pool", None)
                if pool is None:
                    raise ValueError("execution backing reclaim requires native execution slots")
                pool.configure_reclaim(enabled=True, margin_bytes=256 * 1024**2)
            except BaseException as error:
                try:
                    self._close_vmm_store(module)
                except BaseException as cleanup_error:
                    error.add_note(f"Execution backing setup cleanup failed: {cleanup_error!r}")
                raise
        self._vmm_runtime_active = True
        self.state.add_setup("vmm_fast_attach_native_model_arena", time.perf_counter() - start, report.payload_bytes)
        self.state.patched_module_count += report.attached_modules
        self.state.planner_decisions.update(
            {
                "vmm_runtime": "native_model_arena",
                "vmm_backend": "native_model_arena",
                "vmm_native_library": str(library.path),
                "vmm_resident_weight_budget_gb": round(self.vmm_resident_weight_budget_bytes / 1024**3, 4),
                "vmm_staging_buffer_gb": round(self.vmm_staging_buffer_bytes / 1024**3, 4),
                "vmm_staging_slots": (
                    self._vmm_staging_pool.slots if self._vmm_staging_pool is not None
                    else native_transport_kwargs["native_transport_slots"]
                ),
                "vmm_virtual_host_transport": (
                    self._vmm_staging_pool.uses_registered_virtual_host if self._vmm_staging_pool is not None else True
                ),
                "vmm_native_source_cache_slot_mb": native_transport_kwargs.get("native_source_cache_slot_bytes", 0) // 1024**2,
                "vmm_source_cache_gb": self.config.vmm_source_cache_gb,
                "vmm_source_registered_gb": self.config.vmm_source_registered_gb,
                "vmm_native_source_persistent_buffer": bool(self.config.vmm_source_cache_gb),
                "vmm_native_transport": bool(native_transport_kwargs),
                "vmm_native_transport_registered_capacity_bytes": (
                    native_transport_kwargs.get("native_transport_slot_size_bytes", 0)
                    * native_transport_kwargs.get("native_transport_slots", 0)
                ),
                "vmm_native_source_cache_slots": native_transport_kwargs.get("native_source_cache_slots", 0),
                "vmm_native_source_cache_model_windows": native_transport_kwargs.get("native_source_cache_model_windows", False),
                "vmm_native_source_cache_process_limit_bytes": (
                    native_transport_kwargs.get("native_source_cache_process_limit_bytes", 0)
                ),
                "vmm_file_slice_transport": self._vmm_file_slices is not None,
                "vmm_safetensor_slices_bound": int(file_slice_summary.get("bound", 0)),
                "vmm_safetensor_slices_available": int(file_slice_summary.get("available", 0)),
                "vmm_fast_attached_modules": report.attached_modules,
                "vmm_fast_attached_tensors": report.attached_tensors,
                "vmm_execution_auxiliary_ownership": self.config.vmm_execution_auxiliary_ownership,
                "vmm_fast_payload_bytes": report.payload_bytes,
                "vmm_float8_weight_only": self.config.vmm_float8_weight_only,
                "vmm_fast_virtual_bytes": report.virtual_bytes,
                "vmm_fast_page_bytes": report.page_bytes,
            }
        )
        self._prepare_vmm_fast_auxiliary_tensors(module)

    def _prepare_vmm_fast_auxiliary_tensors(self, module: nn.Module) -> None:
        """Preserve auxiliary placement, but account for previously untimed copies.

        This is exclusive to fast VMM. No new stream, async copy, bulk buffer,
        residency decision or deferred work is introduced by these timers.
        """
        if self.config.vmm_component_tensor_ownership:
            return  # Component adapter owns every parameter and bounded buffer.
        self._move_root_local_tensors_to_device(module)
        for module_name, submodule in module.named_modules():
            if isinstance(submodule, nn.Linear) and submodule.weight.device.type == "cpu":
                moved_bytes = sum(
                    _tensor_size_bytes(tensor)
                    for tensor in (*submodule.parameters(recurse=True), *submodule.buffers(recurse=True))
                    if tensor.device != self.execution_device
                )
                start = time.perf_counter()
                self._move_module_tensors_to_execution_device(submodule)
                self.state.add_setup(
                    "vmm_fast_auxiliary_linears_to_device", time.perf_counter() - start, moved_bytes,
                )
            elif module_name and not isinstance(submodule, nn.Linear):
                self._move_small_local_tensors_to_device(submodule)

    def _register_vmm_execution_groups(self, module: nn.Module) -> None:
        """Lease one sequential execution group at a time when one is discoverable.

        The grouping is intentionally model-agnostic: the primary ``ModuleList``
        is selected by the BF16/FP16 linear weight bytes below its direct items.
        This turns a sequence of leaf-level VMM eviction barriers into one barrier
        between substantial execution groups, such as transformer blocks.
        """
        if not self._vmm_runtime_active:
            return
        candidates: list[tuple[int, list[tuple[str, nn.Module, list[tuple[str, nn.Linear]]]]]] = []
        for container_name, container in module.named_modules():
            if not isinstance(container, nn.ModuleList) or len(container) < 2:
                continue
            groups: list[tuple[str, nn.Module, list[tuple[str, nn.Linear]]]] = []
            total_bytes = 0
            for index, group_module in enumerate(container):
                group_name = f"{container_name}.{index}" if container_name else str(index)
                linears: list[tuple[str, nn.Linear]] = []
                for relative_name, child in group_module.named_modules():
                    if not isinstance(child, nn.Linear) or not self._can_patch_linear(child):
                        continue
                    linear_name = f"{group_name}.{relative_name}" if relative_name else group_name
                    if child.weight.dtype not in {torch.float16, torch.bfloat16}:
                        continue
                    linears.append((linear_name, child))
                    total_bytes += _tensor_size_bytes(child.weight)
                if linears:
                    groups.append((group_name, group_module, linears))
            if len(groups) >= 2:
                candidates.append((total_bytes, groups))
        if not candidates:
            return

        _, groups = max(candidates, key=lambda item: item[0])
        max_group_bytes = max(sum(_tensor_size_bytes(linear.weight) for _, linear in linears) for _, _, linears in groups)
        if max_group_bytes > self.vmm_resident_weight_budget_bytes:
            raise ValueError(
                "vmm_runtime resident budget is smaller than one execution group "
                f"({max_group_bytes / 1024**3:.2f} GiB required)."
            )
        if max_group_bytes * 2 > self.vmm_resident_weight_budget_bytes:
            raise ValueError(
                "vmm_runtime resident budget must fit the current and prefetched execution groups "
                f"({max_group_bytes * 2 / 1024**3:.2f} GiB required)."
            )
        if max_group_bytes > self.vmm_staging_buffer_bytes:
            raise ValueError(
                "vmm_runtime staging buffer is smaller than one execution group "
                f"({max_group_bytes / 1024**3:.2f} GiB required)."
            )
        self.state.planner_decisions.update(
            {
                "vmm_execution_group_count": len(groups),
                "vmm_execution_group_max_weight_gb": round(max_group_bytes / 1024**3, 4),
            }
        )
        if self._vmm_file_slices is not None:
            slice_count = 0
            read_runs = 0
            for _group_name, _group_module, linears in groups:
                previous = None
                previous_size = 0
                for _linear_name, linear in linears:
                    file_slice = self._vmm_file_slices.lookup(linear.weight.data)
                    if file_slice is None:
                        continue
                    slice_count += 1
                    if (
                        previous is None
                        or previous.path != file_slice.path
                        or previous.offset_bytes + previous_size != file_slice.offset_bytes
                    ):
                        read_runs += 1
                    previous = file_slice
                    previous_size = file_slice.size_bytes
            self.state.planner_decisions["vmm_file_slice_count"] = slice_count
            self.state.planner_decisions["vmm_file_read_runs"] = read_runs
        self._vmm_execution_groups = [(group_name, linears) for group_name, _, linears in groups]
        from .vmm_model_arena import VmmModelArena

        self._vmm_arena = VmmModelArena(
            self.execution_device.index or 0,
            self.vmm_resident_weight_budget_bytes,
            file_slices=self._vmm_file_slices,
            staging_pool=self._vmm_staging_pool,
            registered_host=self._vmm_host_registry,
        )
        self.state.planner_decisions["vmm_backend"] = "native_cpp_allocator"
        self.state.planner_decisions["vmm_native_library"] = self._vmm_arena.native_library_path
        self.state.planner_decisions["vmm_physical_page_mb"] = round(
            self._vmm_arena.physical_page_bytes / 1024**2, 4
        )
        self._vmm_arena.reserve_groups(
            [(group_name, [(linear_name, linear.weight.data) for linear_name, linear in linears]) for group_name, _, linears in groups]
        )
        self.state.planner_decisions["vmm_persistent_virtual_views"] = self._vmm_arena.stats.persistent_virtual_views
        for group_index, (group_name, group_module, _linears) in enumerate(groups):
            pre_handle = group_module.register_forward_pre_hook(
                lambda _module, _args, index=group_index: self._enter_vmm_execution_group(index)
            )
            try:
                post_handle = group_module.register_forward_hook(
                    lambda _module, _args, _output, name=group_name: self._leave_vmm_execution_group(name),
                    always_call=True,
                )
            except TypeError:  # pragma: no cover - legacy PyTorch compatibility.
                post_handle = group_module.register_forward_hook(
                    lambda _module, _args, _output, name=group_name: self._leave_vmm_execution_group(name)
                )
            self._vmm_group_hooks.extend((pre_handle, post_handle))

    def _schedule_vmm_execution_group(self, group_index: int) -> None:
        """Stage and upload a future group without blocking the compute stream."""
        if group_index >= len(self._vmm_execution_groups):
            return
        group_name, linears = self._vmm_execution_groups[group_index]
        if group_name in self._vmm_pending_group_leases or group_name in self._vmm_active_group_leases:
            return
        if self._vmm_staging_pool is None or self._vmm_upload_stream is None:
            raise RuntimeError("vmm_runtime upload resources were released before scheduling a group")
        if self._vmm_arena is None:
            raise RuntimeError("vmm_runtime model arena was not initialized")
        materializations_before = self._vmm_arena.stats.materializations
        copied_bytes = 0
        start = time.perf_counter()
        leases: list[Any] = []
        try:
            leases.append(
                self._vmm_arena.acquire(
                    group_name,
                    [(linear_name, linear.weight.data) for linear_name, linear in linears],
                    self._vmm_staging_pool,
                    self._vmm_upload_stream,
                    self._vmm_host_registry,
                    self._vmm_file_slices,
                    allow_eviction=not self.config.vmm_fault_fallback,
                )
            )
            copied_bytes = sum(_tensor_size_bytes(linear.weight) for _, linear in linears)
        except BaseException:
            for lease in reversed(leases):
                lease.__exit__(None, None, None)
            raise
        ready_event = self._vmm_arena.mark_upload(group_name, self._vmm_upload_stream, self._vmm_staging_pool)
        self._vmm_pending_group_leases[group_name] = leases
        self._vmm_pending_group_events[group_name] = ready_event
        if self._vmm_arena.stats.materializations != materializations_before:
            self.state.add_copy(f"vmm_prefetch:{group_name}:weights", time.perf_counter() - start, copied_bytes)

    def _submit_vmm_file_prefetch(self, group_index: int) -> None:
        """Read and enqueue the next group while CUDA computes the current one."""
        if self._vmm_prefetch_executor is None or group_index >= len(self._vmm_execution_groups):
            self._schedule_vmm_execution_group(group_index)
            return
        group_name, _linears = self._vmm_execution_groups[group_index]
        with self._vmm_prefetch_lock:
            if (
                group_name in self._vmm_prefetch_futures
                or group_name in self._vmm_pending_group_leases
                or group_name in self._vmm_active_group_leases
            ):
                return

            def worker() -> None:
                torch.cuda.set_device(self.execution_device)
                self._schedule_vmm_execution_group(group_index)

            self._vmm_prefetch_futures[group_name] = self._vmm_prefetch_executor.submit(worker)

    def _enter_vmm_execution_group(self, group_index: int) -> None:
        group_name, _linears = self._vmm_execution_groups[group_index]
        with self._vmm_prefetch_lock:
            future = self._vmm_prefetch_futures.pop(group_name, None)
        if future is not None:
            future.result()
        else:
            self._schedule_vmm_execution_group(group_index)
        if group_name in self._vmm_active_group_leases:
            raise RuntimeError(f"vmm_runtime group {group_name!r} was entered while still active")
        leases = self._vmm_pending_group_leases.pop(group_name)
        ready_event = self._vmm_pending_group_events.pop(group_name)
        torch.cuda.current_stream(self.execution_device).wait_event(ready_event)
        self._vmm_active_group_leases[group_name] = leases
        self._submit_vmm_file_prefetch(group_index + 1)

    def _leave_vmm_execution_group(self, group_name: str) -> None:
        leases = self._vmm_active_group_leases.pop(group_name, ())
        for lease in reversed(leases):
            lease.__exit__(None, None, None)

    def _clear_vmm_execution_groups(self) -> None:
        while self._vmm_group_hooks:
            self._vmm_group_hooks.pop().remove()
        executor = self._vmm_prefetch_executor
        if executor is not None:
            with self._vmm_prefetch_lock:
                futures = list(self._vmm_prefetch_futures.values())
                self._vmm_prefetch_futures.clear()
            for future in futures:
                future.result()
            executor.shutdown(wait=True)
            self._vmm_prefetch_executor = None
        for group_name in list(self._vmm_active_group_leases):
            self._leave_vmm_execution_group(group_name)
        for group_name in list(self._vmm_pending_group_leases):
            self._leave_vmm_pending_group(group_name)
        self._vmm_execution_groups.clear()

    def _leave_vmm_pending_group(self, group_name: str) -> None:
        event = self._vmm_pending_group_events.pop(group_name, None)
        if event is not None:
            event.synchronize()
        leases = self._vmm_pending_group_leases.pop(group_name, ())
        for lease in reversed(leases):
            lease.__exit__(None, None, None)

    def _close_vmm_store(self, module: nn.Module | None = None) -> None:
        if not self._vmm_runtime_active and self._vmm_arena is None and self._vmm_fast_store is None:
            return
        self._vmm_store = None
        self._vmm_runtime_active = False
        if self._vmm_fast_adapter is not None:
            self._vmm_fast_adapter.close()
            self._vmm_fast_adapter = None
        if self._vmm_fast_store is not None:
            self._vmm_fast_store.close()
            self._vmm_fast_store = None
        if self._vmm_arena is not None:
            self._vmm_arena.close()
            self._vmm_arena = None
        if self._vmm_host_registry is not None:
            self._vmm_host_registry.close()
            self._vmm_host_registry = None
        if self._vmm_staging_pool is not None:
            self._vmm_staging_pool.close()
        self._vmm_staging_pool = None
        self._vmm_upload_stream = None
        if self._vmm_file_slices is not None:
            self._vmm_file_slices.close()
            if module is not None and getattr(module, "_ddo_safetensor_slices", None) is self._vmm_file_slices:
                delattr(module, "_ddo_safetensor_slices")
                if hasattr(module, "_ddo_safetensor_slice_summary"):
                    delattr(module, "_ddo_safetensor_slice_summary")
        self._vmm_file_slices = None

    @staticmethod
    def _is_sdnq_layer(module: nn.Module) -> bool:
        """Duck-type SDNQ layers without making SDNQ a DDO dependency."""
        return _is_sdnq_module(module)

    def _prepare_sdnq_runtime(self, module: nn.Module) -> None:
        """Preserve SDNQ forwards while swapping their packed parameters on demand.

        This is deliberately separate from ``linear_runtime``: SDNQ's forward
        owns dequantization/Hadamard behavior and must never be replaced with
        ``F.linear`` by DDO.
        """
        skip_patterns = tuple(re.compile(pattern) for pattern in self.config.skip_modules_pattern)
        resident_patterns = tuple(re.compile(pattern) for pattern in self.config.always_resident_modules_pattern)
        if self.state.resolved_resident_module_patterns:
            resident_module_patterns = tuple(re.compile(pattern) for pattern in self.state.resolved_resident_module_patterns)
        else:
            resident_module_patterns = _resolve_resident_module_patterns(module, self.config)
            self.state.resolved_resident_module_patterns = [pattern.pattern for pattern in resident_module_patterns]

        # Keep SDNQ's own forward/dequantizer, but apply the same generic
        # capacity planning as the dense runtime before choosing residents.
        # Without this, a named profile is loaded yet its recommended budget
        # never reaches ``_select_resident_modules`` in this runtime.
        self._apply_auto_budget_policy(module, skip_patterns, resident_patterns, resident_module_patterns)
        self._move_root_local_tensors_to_device(module)
        # Profile calibration starts from the same zero-resident baseline for
        # dense and SDNQ runtimes.  SDNQ may schedule a later probe only after
        # that workload peak has been measured.
        if self.config.build_profile:
            self.resident_module_budget_bytes = 0
            self.state.planner_decisions["auto_resident_module_budget_gb"] = 0.0
            self.state.planner_decisions["auto_resident_module_decision"] = "profile_calibration"
        if self.resident_module_budget_bytes > 0 and resident_module_patterns:
            start = time.perf_counter()
            selected_bytes = self._select_resident_modules(module, skip_patterns, resident_module_patterns)
            self.state.add_setup("select_resident_modules", time.perf_counter() - start, selected_bytes)
            self.state.planner_decisions["selected_resident_module_gb"] = round(selected_bytes / 1024**3, 4)

        self._select_sdnq_parameters_to_pin(module, skip_patterns)

        for module_name, submodule in module.named_modules():
            if not module_name or (skip_patterns and any(pattern.search(module_name) for pattern in skip_patterns)):
                continue
            if self._is_descendant_of_resident_module(module_name):
                continue
            if module_name in self._resident_module_names:
                start = time.perf_counter()
                moved_bytes = self._move_resident_module_to_execution_device(module_name, submodule)
                self.state.add_setup("resident_budget_modules_to_device", time.perf_counter() - start, moved_bytes)
                continue
            if self._is_sdnq_layer(submodule):
                self._move_sdnq_parameters_to_offload_device(submodule)
                self._patch_sdnq_layer(module_name, submodule)
            elif isinstance(submodule, (nn.Linear, nn.Embedding)):
                start = time.perf_counter()
                moved_bytes = self._move_module_tensors_to_execution_device(submodule)
                self.state.add_setup("dense_sdnq_model_modules_to_device", time.perf_counter() - start, moved_bytes)
            else:
                self._move_small_local_tensors_to_device(submodule)

    def _collect_sdnq_parameters(
        self, module: nn.Module, skip_patterns: tuple[re.Pattern[str], ...]
    ) -> list[tuple[str, nn.Parameter, int]]:
        """Collect the same packed-parameter population for planning and pinning."""
        candidates: list[tuple[str, nn.Parameter, int]] = []
        seen: set[int] = set()
        for name, layer in module.named_modules():
            if not name or not self._is_sdnq_layer(layer):
                continue
            if (skip_patterns and any(pattern.search(name) for pattern in skip_patterns)) or (
                name in self._resident_module_names or self._is_descendant_of_resident_module(name)
            ):
                continue
            for parameter_name, parameter in layer.named_parameters(recurse=False):
                if id(parameter) not in seen:
                    seen.add(id(parameter))
                    candidates.append((f"{name}.{parameter_name}", parameter, _tensor_size_bytes(parameter.data)))
        return candidates

    def _select_sdnq_parameters_to_pin(
        self, module: nn.Module, skip_patterns: tuple[re.Pattern[str], ...]
    ) -> None:
        """Bound packed-parameter pinning without changing residency heuristics.

        Include scales and other backend parameters, not dense weight shapes.
        Existing pinned tensors remain owned by their loader and consume the
        ceiling; DDO never unpins them to satisfy a smaller requested budget.
        """
        candidates = self._collect_sdnq_parameters(module, skip_patterns)
        candidate_bytes = sum(size for _, _, size in candidates)
        limits = [candidate_bytes]
        if self.pin_weight_budget_bytes > 0:
            limits.append(self.pin_weight_budget_bytes)
        if self.pin_weight_budget_ratio > 0:
            limits.append(int(candidate_bytes * self.pin_weight_budget_ratio))
        if self.max_pin_weight_budget_bytes > 0:
            limits.append(self.max_pin_weight_budget_bytes)
        if self.available_system_ram_bytes > 0:
            limits.append(max(0, self.available_system_ram_bytes - self.system_ram_headroom_bytes))
        budget = min(limits)
        if not self.config.pin_cpu_memory or self._skip_pin_weights or self._pin_memory_disabled:
            budget = 0
        existing_bytes = sum(
            size for _, parameter, size in candidates
            if parameter.device.type == "cpu" and parameter.data.is_pinned()
        )
        remaining = max(0, budget - existing_bytes)
        ordered = candidates
        if self.pin_weight_selection == "largest":
            ordered = _largest_first_order(candidates)
        elif self.pin_weight_selection == "spread":
            ordered = _spread_order(candidates, budget)
        self._sdnq_parameters_to_pin.clear()
        self._sdnq_parameters_seen.clear()
        for _, parameter, size in ordered:
            if parameter.device.type == "cpu" and parameter.data.is_pinned():
                continue
            if budget > 0 and 0 < size <= remaining:
                self._sdnq_parameters_to_pin.add(id(parameter))
                remaining -= size
        self.state.planner_decisions.update({
            "sdnq_candidate_parameter_bytes": candidate_bytes,
            "sdnq_pin_parameter_budget_bytes": budget,
            "sdnq_existing_pinned_parameter_bytes": existing_bytes,
            "sdnq_existing_pinned_over_budget_bytes": max(0, existing_bytes - budget),
        })

    def _move_sdnq_parameters_to_offload_device(self, layer: nn.Module) -> None:
        for parameter_name, parameter in layer.named_parameters(recurse=False):
            if id(parameter) in self._sdnq_parameters_seen:
                continue
            self._sdnq_parameters_seen.add(id(parameter))
            byte_count = _tensor_size_bytes(parameter.data)
            if parameter.device != self.offload_device:
                start = time.perf_counter()
                parameter.data = parameter.data.to(self.offload_device)
                self.state.add_setup(f"sdnq_{parameter_name}_to_offload", time.perf_counter() - start, byte_count)
            if (
                id(parameter) in self._sdnq_parameters_to_pin
                and self.offload_device.type == "cpu"
                and parameter.device.type == "cpu"
                and not self._pin_memory_disabled
                and not parameter.data.is_pinned()
            ):
                try:
                    parameter.data = parameter.data.pin_memory()
                except _PIN_MEMORY_ERRORS as exc:
                    if not self.config.allow_pin_memory_fallback:
                        raise
                    self._disable_pin_memory("pin_sdnq_parameters_failed", exc)
            if parameter.device.type == "cpu":
                if parameter.data.is_pinned():
                    self.state.sdnq_pinned_parameter_count += 1
                    self.state.sdnq_pinned_parameter_bytes += byte_count
                else:
                    self.state.sdnq_unpinned_parameter_count += 1
                    self.state.sdnq_unpinned_parameter_bytes += byte_count

    def _patch_sdnq_layer(self, module_name: str, layer: nn.Module) -> None:
        original_forward = layer.forward
        self._patched_modules.append((layer, original_forward))
        self.state.patched_module_count += 1

        def dynamic_sdnq_forward(patched_layer, *args, **kwargs):
            swapped: list[tuple[torch.nn.Parameter, torch.Tensor]] = []
            try:
                for parameter_name, parameter in patched_layer.named_parameters(recurse=False):
                    if parameter.device == self.execution_device:
                        continue
                    source = parameter.data
                    start = time.perf_counter()
                    parameter.data = source.to(self.execution_device, non_blocking=True)
                    self.state.add_copy(
                        f"sdnq:{module_name}:{parameter_name}", time.perf_counter() - start, _tensor_size_bytes(parameter.data)
                    )
                    swapped.append((parameter, source))
                return original_forward(*args, **kwargs)
            finally:
                for parameter, source in reversed(swapped):
                    parameter.data = source

        layer.forward = dynamic_sdnq_forward.__get__(layer, layer.__class__)

    def _collect_linear_modules_to_pin(
        self,
        module: nn.Module,
        skip_patterns: tuple[re.Pattern[str], ...],
        resident_patterns: tuple[re.Pattern[str], ...],
    ) -> list[tuple[str, nn.Module, int]]:
        candidates: list[tuple[str, nn.Module, int]] = []
        for module_name, submodule in module.named_modules():
            targets = (nn.Linear, nn.Embedding)
            if self.config.linear_convolution_offload:
                targets += (nn.Conv1d, nn.Conv2d, nn.Conv3d)
            if module_name == "" or not isinstance(submodule, targets):
                continue
            if isinstance(submodule, nn.Linear) and not self._can_patch_linear(submodule):
                continue
            if skip_patterns and any(pattern.search(module_name) for pattern in skip_patterns):
                continue
            if self._is_descendant_of_resident_module(module_name):
                continue
            if module_name in self._resident_module_names:
                continue
            if resident_patterns and any(pattern.search(module_name) for pattern in resident_patterns):
                continue
            if submodule.weight.device.type == "cpu" and not submodule.weight.data.is_pinned():
                candidates.append((module_name, submodule, _tensor_size_bytes(submodule.weight.data)))
        return candidates

    def _move_linear_to_runtime_devices(
        self,
        module_name: str,
        linear: nn.Linear,
        modules_to_pin: list[tuple[str, nn.Module, int]] | None,
    ) -> None:
        if linear.weight.device != self.offload_device:
            start = time.perf_counter()
            weight_bytes = _tensor_size_bytes(linear.weight.data)
            linear.weight.data = linear.weight.data.to(self.offload_device)
            self.state.add_setup("linear_weights_to_offload", time.perf_counter() - start, weight_bytes)
        if linear.bias is not None and linear.bias.device != self.execution_device:
            start = time.perf_counter()
            bias_bytes = _tensor_size_bytes(linear.bias.data)
            linear.bias.data = linear.bias.data.to(self.execution_device)
            self.state.add_setup("linear_bias_to_device", time.perf_counter() - start, bias_bytes)
        if modules_to_pin is not None and linear.weight.device.type == "cpu" and not linear.weight.data.is_pinned():
            modules_to_pin.append((module_name, linear, _tensor_size_bytes(linear.weight.data)))

    def _move_embedding_to_runtime_devices(
        self,
        module_name: str,
        embedding: nn.Embedding,
        modules_to_pin: list[tuple[str, nn.Module, int]] | None,
    ) -> None:
        if embedding.weight.device != self.offload_device:
            start = time.perf_counter()
            weight_bytes = _tensor_size_bytes(embedding.weight.data)
            embedding.weight.data = embedding.weight.data.to(self.offload_device)
            self.state.add_setup("embedding_weights_to_offload", time.perf_counter() - start, weight_bytes)
        if modules_to_pin is not None and embedding.weight.device.type == "cpu" and not embedding.weight.data.is_pinned():
            modules_to_pin.append((module_name, embedding, _tensor_size_bytes(embedding.weight.data)))

    def _select_linear_weights_to_pin(self, candidates: list[tuple[str, nn.Module, int]]) -> list[tuple[str, nn.Module]]:
        candidate_bytes = sum(weight_bytes for _, _, weight_bytes in candidates)
        if self._force_full_pin_weights:
            self.state.planner_decisions["resolved_pin_weight_budget_mode"] = "snap_to_full_pin"
            self.state.planner_decisions["resolved_pin_weight_budget_gb"] = round(candidate_bytes / 1024**3, 4)
            self.state.selected_pinned_linear_weights = [module_name for module_name, _, _ in candidates]
            return [(module_name, linear) for module_name, linear, _ in candidates]
        pin_weight_budget_bytes = self.pin_weight_budget_bytes
        requested_unlimited_pin = pin_weight_budget_bytes <= 0 and self.pin_weight_budget_ratio <= 0
        if pin_weight_budget_bytes <= 0 and self.pin_weight_budget_ratio > 0:
            pin_weight_budget_bytes = int(candidate_bytes * self.pin_weight_budget_ratio)
        if pin_weight_budget_bytes > 0 and self.max_pin_weight_budget_bytes > 0:
            pin_weight_budget_bytes = min(pin_weight_budget_bytes, self.max_pin_weight_budget_bytes)
        if candidate_bytes > 0 and pin_weight_budget_bytes >= int(candidate_bytes * 0.95):
            pin_weight_budget_bytes = 0
            self.state.planner_decisions["pin_weight_budget_snap_to_full"] = True
        if pin_weight_budget_bytes <= 0:
            self.state.planner_decisions["resolved_pin_weight_budget_mode"] = (
                "unlimited_full_pin" if requested_unlimited_pin else "snap_to_full_pin"
            )
            self.state.planner_decisions["resolved_pin_weight_budget_gb"] = round(candidate_bytes / 1024**3, 4)
            self.state.selected_pinned_linear_weights = [module_name for module_name, _, _ in candidates]
            return [(module_name, linear) for module_name, linear, _ in candidates]

        self.state.planner_decisions["resolved_pin_weight_budget_mode"] = "limited"
        self.state.planner_decisions["resolved_pin_weight_budget_gb"] = round(pin_weight_budget_bytes / 1024**3, 4)
        ordered_candidates = candidates
        if self.pin_weight_selection == "spread":
            ordered_candidates = _spread_order(candidates, pin_weight_budget_bytes)
        elif self.pin_weight_selection == "largest":
            ordered_candidates = _largest_first_order(candidates)

        selected_linears: list[tuple[str, nn.Module]] = []
        selected_bytes = 0
        selected_names: list[str] = []
        for module_name, linear, weight_bytes in ordered_candidates:
            if selected_bytes + weight_bytes > pin_weight_budget_bytes:
                continue
            selected_linears.append((module_name, linear))
            selected_names.append(module_name)
            selected_bytes += weight_bytes

        self.state.selected_pinned_linear_weights = selected_names
        return selected_linears

    def _apply_auto_budget_policy(
        self,
        module: nn.Module,
        skip_patterns: tuple[re.Pattern[str], ...],
        resident_patterns: tuple[re.Pattern[str], ...],
        resident_module_patterns: tuple[re.Pattern[str], ...],
    ) -> None:
        if self.auto_budget_policy == _AUTO_BUDGET_DISABLED:
            return

        if self.execution_mode == "sdnq_runtime":
            # Packed weights, scales and correction tensors are transferred by
            # the SDNQ wrapper; dense fallback Linears are kept on the device.
            # Dense shape eligibility must not define SDNQ pin/RAM admission.
            candidate_weight_bytes = sum(
                size for _, _, size in self._collect_sdnq_parameters(module, skip_patterns)
            )
        else:
            candidate_weight_bytes = sum(
                weight_bytes
                for _, _, weight_bytes in self._collect_linear_modules_to_pin(module, skip_patterns, resident_patterns)
            )
        candidate_module_bytes = 0
        if resident_module_patterns:
            candidate_module_bytes = sum(
                module_bytes
                for module_name, submodule in module.named_modules()
                if module_name
                and not (skip_patterns and any(pattern.search(module_name) for pattern in skip_patterns))
                and any(pattern.search(module_name) for pattern in resident_module_patterns)
                for module_bytes in (_module_size_bytes(submodule),)
            )

        self.state.planner_decisions.update(
            {
                "auto_budget_policy": self.auto_budget_policy,
                "candidate_weight_gb": round(candidate_weight_bytes / 1024**3, 4),
                "candidate_resident_module_gb": round(candidate_module_bytes / 1024**3, 4),
                "available_system_ram_gb": round(self.available_system_ram_bytes / 1024**3, 4),
                "system_ram_headroom_gb": round(self.system_ram_headroom_bytes / 1024**3, 4),
            }
        )

        total_vram_gb = get_cuda_total_vram_gb(self.execution_device)
        total_vram_bytes = int(total_vram_gb * 1024**3)
        model_to_vram_ratio = candidate_module_bytes / total_vram_bytes if total_vram_bytes > 0 else 0.0
        if total_vram_gb > 0:
            self.state.planner_decisions["cuda_total_vram_gb"] = round(total_vram_gb, 4)
            self.state.planner_decisions["auto_model_to_vram_ratio"] = round(model_to_vram_ratio, 4)

        usable_ram_bytes = max(0, self.available_system_ram_bytes - self.system_ram_headroom_bytes)
        requested_profile_resident_bytes = int(
            max(0.0, float(self.config.profile_resident_module_budget_gb)) * 1024**3
        )
        can_auto_full_pin = (
            self.config.pin_cpu_memory
            and self.pin_weight_budget_bytes <= 0
            and self.pin_weight_budget_ratio <= 0
            and self.resident_module_budget_bytes <= 0
            and self.max_pin_weight_budget_bytes <= 0
            and self.available_system_ram_bytes > 0
            and candidate_weight_bytes > 0
            and usable_ram_bytes >= candidate_weight_bytes
            and self.config.auto_full_pin_min_model_to_vram_ratio > 0
            and model_to_vram_ratio >= self.config.auto_full_pin_min_model_to_vram_ratio
        )
        profile_resident_budget_bytes = min(requested_profile_resident_bytes, candidate_module_bytes)
        can_apply_profile_resident_budget = (
            can_auto_full_pin
            and profile_resident_budget_bytes > 0
            and usable_ram_bytes >= candidate_weight_bytes + profile_resident_budget_bytes
        )
        self.state.planner_decisions["auto_usable_system_ram_gb"] = round(usable_ram_bytes / 1024**3, 4)
        self.state.planner_decisions["auto_full_pin_min_model_to_vram_ratio"] = (
            self.config.auto_full_pin_min_model_to_vram_ratio
        )
        self.state.planner_decisions["profile_resident_module_budget_requested_gb"] = round(
            requested_profile_resident_bytes / 1024**3, 4
        )

        if self.resident_module_budget_bytes <= 0 and candidate_module_bytes > 0 and not can_auto_full_pin:
            budget = int(candidate_module_bytes * 0.25)
            if total_vram_gb > 0:
                vram_headroom_gb = self.config.auto_vram_headroom_gb
                if vram_headroom_gb <= 0:
                    if total_vram_gb <= 8.5:
                        vram_headroom_gb = 3.0 if model_to_vram_ratio <= 2.5 else 2.0
                    elif total_vram_gb <= 12.5:
                        vram_headroom_gb = 2.5
                    else:
                        vram_headroom_gb = max(3.0, total_vram_gb * 0.15)
                    self.state.planner_decisions["auto_model_to_vram_ratio"] = round(model_to_vram_ratio, 4)
                vram_target_gb = max(1.0, total_vram_gb - vram_headroom_gb)
                vram_target_bytes = int(vram_target_gb * 1024**3)
                candidate_exceeds_vram = candidate_module_bytes > int(total_vram_gb * 1024**3)
                if candidate_exceeds_vram:
                    budget = max(budget, vram_target_bytes)
                    budget = min(budget, candidate_module_bytes)
                    self.state.planner_decisions["auto_resident_module_budget_vram_target_gb"] = round(
                        vram_target_gb, 4
                    )
                    self.state.planner_decisions["auto_vram_headroom_gb"] = round(vram_headroom_gb, 4)
                if budget > vram_target_bytes:
                    budget = vram_target_bytes
                    self.state.planner_decisions["auto_resident_module_budget_vram_cap_gb"] = round(vram_target_gb, 4)
                    self.state.planner_decisions["auto_vram_headroom_gb"] = round(vram_headroom_gb, 4)
                    self.state.planner_decisions["auto_resident_module_budget_vram_cap_reason"] = (
                        "cuda_vram_headroom"
                    )
            if self.config._profile_budget_applied:
                budget = min(requested_profile_resident_bytes, candidate_module_bytes)
            if self.max_resident_module_budget_bytes > 0:
                budget = min(budget, self.max_resident_module_budget_bytes)
            self.resident_module_budget_bytes = budget
            self.state.planner_decisions["auto_resident_module_budget_gb"] = round(budget / 1024**3, 4)
        elif can_auto_full_pin:
            if can_apply_profile_resident_budget:
                self.resident_module_budget_bytes = profile_resident_budget_bytes
                self.state.planner_decisions["auto_resident_module_budget_gb"] = round(
                    profile_resident_budget_bytes / 1024**3, 4
                )
                self.state.planner_decisions["auto_resident_module_decision"] = "full_pin_profile_resident"
            else:
                self.state.planner_decisions["auto_resident_module_budget_gb"] = 0.0
                self.state.planner_decisions["auto_resident_module_decision"] = "zero_for_full_pin"
                if requested_profile_resident_bytes > 0:
                    self.state.planner_decisions["profile_resident_module_skip_reason"] = "insufficient_ram"

        if self.pin_weight_budget_bytes <= 0 and self.pin_weight_budget_ratio <= 0 and candidate_weight_bytes > 0:
            if can_auto_full_pin:
                ratio = 1.0
                budget = candidate_weight_bytes
                self.state.planner_decisions["auto_pin_weight_decision"] = (
                    "full_pin_profile_resident" if can_apply_profile_resident_budget else "full_pin_zero_resident"
                )
            elif candidate_weight_bytes <= 8 * 1024**3:
                ratio = 1.0
                budget = int(candidate_weight_bytes * ratio)
            elif candidate_weight_bytes <= 16 * 1024**3:
                ratio = 0.85
                budget = int(candidate_weight_bytes * ratio)
            else:
                ratio = 0.75
                budget = int(candidate_weight_bytes * ratio)
            if self.max_pin_weight_budget_bytes > 0:
                budget = min(budget, self.max_pin_weight_budget_bytes)
            if self.available_system_ram_bytes > 0:
                required_ram_bytes = candidate_weight_bytes + self.resident_module_budget_bytes
                self.state.planner_decisions["auto_required_system_ram_gb"] = round(required_ram_bytes / 1024**3, 4)
                if usable_ram_bytes < required_ram_bytes:
                    budget = 0
                    ratio = 0.0
                    self._skip_pin_weights = True
                    self.state.planner_decisions["auto_pin_weight_decision"] = "skip_insufficient_ram"
                elif not can_auto_full_pin:
                    self.state.planner_decisions["auto_pin_weight_decision"] = "budgeted"
            elif not can_auto_full_pin:
                self.state.planner_decisions["auto_pin_weight_decision"] = "budgeted"
            self.pin_weight_budget_bytes = budget
            self.state.planner_decisions["auto_pin_weight_budget_gb"] = round(budget / 1024**3, 4)
            self.state.planner_decisions["auto_pin_weight_budget_ratio"] = ratio

    def _select_resident_modules(
        self,
        module: nn.Module,
        skip_patterns: tuple[re.Pattern[str], ...],
        module_patterns: tuple[re.Pattern[str], ...],
    ) -> int:
        candidates: list[tuple[str, nn.Module, int]] = []
        for module_name, submodule in module.named_modules():
            if module_name == "":
                continue
            if skip_patterns and any(pattern.search(module_name) for pattern in skip_patterns):
                continue
            if not any(pattern.search(module_name) for pattern in module_patterns):
                continue
            if any(_is_module_descendant(module_name, selected_name) for selected_name in self._resident_module_names):
                continue
            candidates.append((module_name, submodule, _module_size_bytes(submodule)))

        ordered_candidates = candidates
        if self.resident_module_selection == "spread":
            ordered_candidates = _spread_order(candidates, self.resident_module_budget_bytes)
        elif self.resident_module_selection == "largest":
            ordered_candidates = _largest_first_order(candidates)

        selected_bytes = 0
        for module_name, _, module_bytes in ordered_candidates:
            if selected_bytes + module_bytes > self.resident_module_budget_bytes:
                continue
            self._resident_module_names.add(module_name)
            self.state.selected_resident_modules.append(module_name)
            selected_bytes += module_bytes
        return selected_bytes

    def _is_descendant_of_resident_module(self, module_name: str) -> bool:
        return any(_is_module_descendant(module_name, resident_name) for resident_name in self._resident_module_names)

    def _move_resident_module_to_execution_device(self, _module_name: str, module: nn.Module) -> int:
        return self._move_module_tensors_to_execution_device(module)

    def _move_module_tensors_to_execution_device(self, module: nn.Module) -> int:
        moved_bytes = 0
        for parameter in module.parameters(recurse=True):
            tensor_bytes = _tensor_size_bytes(parameter.data)
            moved_bytes += tensor_bytes
            if parameter.device != self.execution_device:
                parameter.data = parameter.data.to(self.execution_device)
        for buffer in module.buffers(recurse=True):
            tensor_bytes = _tensor_size_bytes(buffer.data)
            moved_bytes += tensor_bytes
            if buffer.device != self.execution_device:
                buffer.data = buffer.data.to(self.execution_device)
        return moved_bytes

    def _move_root_local_tensors_to_device(self, module: nn.Module) -> None:
        start = time.perf_counter()
        moved_bytes = 0
        for parameter in module.parameters(recurse=False):
            if parameter.device == self.execution_device:
                continue
            tensor_bytes = _tensor_size_bytes(parameter.data)
            parameter.data = parameter.data.to(self.execution_device)
            moved_bytes += tensor_bytes
        for buffer in module.buffers(recurse=False):
            if buffer.device == self.execution_device:
                continue
            tensor_bytes = _tensor_size_bytes(buffer.data)
            buffer.data = buffer.data.to(self.execution_device)
            moved_bytes += tensor_bytes
        if moved_bytes:
            self.state.add_setup("root_tensors_to_device", time.perf_counter() - start, moved_bytes)

    def _move_small_local_tensors_to_device(self, module: nn.Module) -> int:
        moved_bytes = 0
        for parameter in module.parameters(recurse=False):
            if parameter.device == self.execution_device:
                continue
            tensor_bytes = _tensor_size_bytes(parameter.data)
            if tensor_bytes > self.config.small_tensor_threshold_bytes:
                continue
            start = time.perf_counter()
            parameter.data = parameter.data.to(self.execution_device)
            self.state.add_setup("small_parameters_to_device", time.perf_counter() - start, tensor_bytes)
            moved_bytes += tensor_bytes
        for buffer in module.buffers(recurse=False):
            if buffer.device == self.execution_device:
                continue
            tensor_bytes = _tensor_size_bytes(buffer.data)
            if tensor_bytes > self.config.small_tensor_threshold_bytes:
                continue
            start = time.perf_counter()
            buffer.data = buffer.data.to(self.execution_device)
            self.state.add_setup("small_buffers_to_device", time.perf_counter() - start, tensor_bytes)
            moved_bytes += tensor_bytes
        return moved_bytes

    def _large_local_tensors(self, module: nn.Module) -> list[torch.Tensor]:
        """Local parameters/buffers above the small-tensor threshold, which no route manages."""
        return [
            tensor
            for tensor in (*module.parameters(recurse=False), *module.buffers(recurse=False))
            if _tensor_size_bytes(tensor.data) > self.config.small_tensor_threshold_bytes
        ]

    def _place_unmanaged_large_tensors(self, tensors: list[torch.Tensor]) -> None:
        """Report unmanaged large tensors; move them only with the explicit opt-in.

        Unused submodules (for example a vision tower behind a text-only prompt)
        can legitimately keep such weights on the offload device, so the default
        only records them instead of refusing the component.
        """
        total_bytes = sum(_tensor_size_bytes(tensor.data) for tensor in tensors)
        decisions = self.state.planner_decisions
        decisions["unmanaged_large_tensor_count"] = len(tensors)
        decisions["unmanaged_large_tensor_gb"] = round(total_bytes / 1024**3, 4)
        resident = self.config.resident_unmanaged_parameters and bool(tensors)
        decisions["unmanaged_large_tensor_placement"] = (
            "none" if not tensors else "execution_device" if resident else "offload_device"
        )
        if not resident:
            return
        start = time.perf_counter()
        for tensor in tensors:
            if tensor.device != self.execution_device:
                tensor.data = tensor.data.to(self.execution_device)
        self.state.add_setup("unmanaged_large_tensors_to_device", time.perf_counter() - start, total_bytes)

    def _pin_linear_weights(self, linears: list[tuple[str, nn.Module]]) -> int:
        pinned_bytes = 0
        assignment_lock = threading.Lock()

        def pin_linear(module_name: str, linear: nn.Module) -> tuple[int, bool]:
            weight = linear.weight.data
            cached = self._get_cached_pinned_weight(module_name, weight)
            if cached is not None:
                pinned = cached
                cache_hit = True
            else:
                pinned = weight.pin_memory()
                cache_hit = False
            pinned = self._store_cached_pinned_weight(module_name, pinned)
            tensor_bytes = _tensor_size_bytes(pinned)
            with assignment_lock:
                linear.weight.data = pinned
            return tensor_bytes, cache_hit

        def record_pinned(result: tuple[int, bool]) -> None:
            nonlocal pinned_bytes
            tensor_bytes, cache_hit = result
            pinned_bytes += tensor_bytes
            if cache_hit:
                self.state.add_setup("pinned_weight_cache_hit", 0.0, tensor_bytes)

        if self.pin_cpu_workers == 1:
            for module_name, linear in linears:
                try:
                    record_pinned(pin_linear(module_name, linear))
                except _PIN_MEMORY_ERRORS as exc:
                    if not self.config.allow_pin_memory_fallback:
                        raise
                    self._disable_pin_memory("pin_linear_weights_failed", exc)
                    break
            return pinned_bytes

        linears_iter = iter(linears)
        with ThreadPoolExecutor(max_workers=self.pin_cpu_workers) as executor:
            futures = set()

            def submit_next() -> bool:
                try:
                    module_name, linear = next(linears_iter)
                except StopIteration:
                    return False
                futures.add(executor.submit(pin_linear, module_name, linear))
                return True

            for _ in range(self.pin_cpu_workers):
                if not submit_next():
                    break

            while futures:
                for future in as_completed(futures):
                    futures.remove(future)
                    try:
                        record_pinned(future.result())
                    except _PIN_MEMORY_ERRORS as exc:
                        if not self.config.allow_pin_memory_fallback:
                            raise
                        self._disable_pin_memory("pin_linear_weights_failed", exc)
                        for pending in futures:
                            pending.cancel()
                        return pinned_bytes
                    if not self._pin_memory_disabled:
                        submit_next()
                    break
        return pinned_bytes

    def _get_cached_pinned_weight(self, module_name: str, tensor: torch.Tensor) -> torch.Tensor | None:
        if not self.config.cache_pinned_weights:
            return None
        cache_key = self._pinned_weight_cache_key(module_name, tensor)
        with _DYNAMIC_OFFLOAD_PINNED_TENSOR_CACHE_LOCK:
            cached = _DYNAMIC_OFFLOAD_PINNED_TENSOR_CACHE.get(cache_key)
        if cached is None:
            return None
        if cached.shape != tensor.shape or cached.dtype != tensor.dtype:
            return None
        return cached

    def _store_cached_pinned_weight(self, module_name: str, tensor: torch.Tensor) -> torch.Tensor:
        if not self.config.cache_pinned_weights or not tensor.is_pinned():
            return tensor
        cache_key = self._pinned_weight_cache_key(module_name, tensor)
        with _DYNAMIC_OFFLOAD_PINNED_TENSOR_CACHE_LOCK:
            cached = _DYNAMIC_OFFLOAD_PINNED_TENSOR_CACHE.setdefault(cache_key, tensor)
        return cached

    def _pinned_weight_cache_key(self, module_name: str, tensor: torch.Tensor) -> tuple[Any, ...]:
        return (
            "v1",
            self._pinned_weight_cache_namespace,
            module_name,
            tuple(tensor.shape),
            str(tensor.dtype),
            tensor.numel(),
            tensor.element_size(),
        )

    def _disable_pin_memory(self, action: str, exc: BaseException) -> None:
        if self._pin_memory_disabled:
            return
        self._pin_memory_disabled = True
        self.state.add_setup(action, 0.0, 0)
        if self.config.verbose:
            print(
                f"  [dynamic-offload] {action}: disabling pinned CPU memory fallback after {type(exc).__name__}: {exc}",
                flush=True,
            )

    @staticmethod
    def _can_patch_linear(linear: nn.Linear) -> bool:
        weight = getattr(linear, "weight", None)
        in_features = getattr(linear, "in_features", None)
        out_features = getattr(linear, "out_features", None)
        return (
            isinstance(weight, torch.Tensor)
            and weight.ndim == 2
            and in_features is not None
            and out_features is not None
            and tuple(weight.shape) == (out_features, in_features)
        )

    def _patch_linear(self, linear: nn.Linear) -> None:
        original_forward = linear.forward
        self._patched_modules.append((linear, original_forward))
        self.state.patched_module_count += 1

        def dynamic_linear_forward(patched_linear, input):
            weight = self._to_input_device(patched_linear.weight, input, "linear_weight")
            bias = self._to_input_device(patched_linear.bias, input, "linear_bias")
            if self.linear_runtime_strategy == "swap":
                source_weight = patched_linear.weight.data
                source_bias = None if patched_linear.bias is None else patched_linear.bias.data
                patched_linear.weight.data = weight
                if patched_linear.bias is not None:
                    patched_linear.bias.data = bias
                try:
                    return original_forward(input)
                finally:
                    patched_linear.weight.data = source_weight
                    if patched_linear.bias is not None:
                        patched_linear.bias.data = source_bias
            return F.linear(input, weight, bias)

        linear.forward = dynamic_linear_forward.__get__(linear, linear.__class__)

    def _patch_vmm_linear(self, module_name: str, linear: nn.Linear) -> None:
        """Execute one standard linear with a scoped VMM-backed weight view."""
        if not self._vmm_runtime_active:
            raise RuntimeError("vmm_runtime was not initialized")
        original_forward = linear.forward
        self._patched_modules.append((linear, original_forward))
        self.state.patched_module_count += 1

        def dynamic_vmm_linear_forward(patched_linear, input):
            source_weight = patched_linear.weight.data
            if source_weight.device.type != "cpu":
                raise RuntimeError(f"vmm_runtime weight {module_name!r} must remain on CPU")
            if input.device != self.execution_device:
                input = self._move_value_to_execution_device(input, f"vmm:{module_name}:input")

            if self._vmm_arena is not None and self._vmm_arena.contains_weight(module_name):
                mapped_weight = self._vmm_arena.weight(module_name)
                weight = mapped_weight if mapped_weight.dtype == input.dtype else mapped_weight.to(dtype=input.dtype)
                bias = self._to_input_device(patched_linear.bias, input, f"vmm:{module_name}:bias")
                return F.linear(input, weight, bias)

            raise RuntimeError(
                f"vmm_runtime linear {module_name!r} was patched but not assigned to the native VMM arena"
            )

        linear.forward = dynamic_vmm_linear_forward.__get__(linear, linear.__class__)

    def _patch_embedding(self, embedding: nn.Embedding) -> None:
        original_forward = embedding.forward
        self._patched_modules.append((embedding, original_forward))
        self.state.patched_module_count += 1

        def dynamic_embedding_forward(patched_embedding, input):
            weight = self._to_input_device(patched_embedding.weight, input, "embedding_weight", cast_to_input_dtype=False)
            if self.linear_runtime_strategy == "swap":
                source_weight = patched_embedding.weight.data
                patched_embedding.weight.data = weight
                try:
                    return original_forward(input)
                finally:
                    patched_embedding.weight.data = source_weight
            return F.embedding(
                input,
                weight,
                patched_embedding.padding_idx,
                patched_embedding.max_norm,
                patched_embedding.norm_type,
                patched_embedding.scale_grad_by_freq,
                patched_embedding.sparse,
            )

        embedding.forward = dynamic_embedding_forward.__get__(embedding, embedding.__class__)

    def _to_input_device(
        self,
        tensor: torch.Tensor | None,
        input: torch.Tensor,
        name: str,
        *,
        cast_to_input_dtype: bool = True,
    ) -> torch.Tensor | None:
        if tensor is None:
            return None
        if tensor.device == input.device and (not cast_to_input_dtype or tensor.dtype == input.dtype):
            return tensor
        start = time.perf_counter()
        dtype = input.dtype if cast_to_input_dtype else tensor.dtype
        moved = tensor.to(device=input.device, dtype=dtype, non_blocking=True)
        self.state.add_copy(name, time.perf_counter() - start, _tensor_size_bytes(moved))
        return moved

    def print_profile_summary(self, *, top_n: int = 8) -> None:
        summary = self.state.as_dict()
        setup_runtime = summary["setup_runtime"]
        setup_seconds = sum(item["seconds"] for item in setup_runtime.values())
        setup_gb = sum(item["gb"] for item in setup_runtime.values())
        copy_runtime = summary["copy_runtime"]
        copy_seconds = sum(item["seconds"] for item in copy_runtime.values())
        copy_gb = sum(item["gb"] for item in copy_runtime.values())
        print(
            "  [dynamic-offload-profile] "
            f"summary: mode={self.execution_mode} modules={summary['module_count']} "
            f"patched={summary['patched_module_count']} setup_seconds={setup_seconds:.4f} "
            f"setup_gb={setup_gb:.4f} copy_seconds={copy_seconds:.4f} "
            f"copy_gb={copy_gb:.4f}",
            flush=True,
        )

        selected_modules = summary["selected_resident_modules"]
        resolved_patterns = summary["resolved_resident_module_patterns"]
        if resolved_patterns:
            print(
                "  [dynamic-offload-profile] "
                f"resolved_resident_module_patterns={resolved_patterns}",
                flush=True,
            )

        planner_decisions = summary["planner_decisions"]
        if planner_decisions:
            print(
                "  [dynamic-offload-profile] "
                f"planner_decisions={planner_decisions}",
                flush=True,
            )

        vmm_stats = self.vmm_runtime_stats()
        if vmm_stats is not None and "arena_materializations" in vmm_stats:
            print(
                "  [dynamic-offload-profile] "
                "vmm_arena: "
                f"resident_gb={vmm_stats['arena_resident_bytes'] / 1024**3:.4f} "
                f"materializations={vmm_stats['arena_materializations']} "
                f"temporary_fallbacks={vmm_stats['arena_temporary_fallbacks']} "
                f"temporary_gb={vmm_stats['arena_temporary_bytes'] / 1024**3:.4f} "
                f"persistent_virtual_views={vmm_stats.get('arena_persistent_virtual_views', 0)} "
                f"file_stage_seconds={vmm_stats['arena_file_slice_staging_seconds']:.4f} "
                f"direct_dma_seconds={vmm_stats['arena_direct_dma_seconds']:.4f} "
                f"host_cache_gb={vmm_stats.get('host_cache_registered_bytes', 0) / 1024**3:.4f} "
                f"host_cache_skipped_gb={vmm_stats.get('host_cache_skipped_bytes', 0) / 1024**3:.4f}",
                flush=True,
            )

        if selected_modules:
            print(
                "  [dynamic-offload-profile] "
                f"resident_modules={selected_modules}",
                flush=True,
            )

        selected_linear_weights = summary["selected_resident_linear_weights"]
        if selected_linear_weights:
            print(
                "  [dynamic-offload-profile] "
                f"resident_linear_weights={selected_linear_weights[:top_n]} "
                f"count={len(selected_linear_weights)}",
                flush=True,
            )

        selected_pinned_linear_weights = summary["selected_pinned_linear_weights"]
        if selected_pinned_linear_weights:
            print(
                "  [dynamic-offload-profile] "
                f"pinned_linear_weights={selected_pinned_linear_weights[:top_n]} "
                f"count={len(selected_pinned_linear_weights)}",
                flush=True,
            )

        if setup_runtime:
            print("  [dynamic-offload-profile] setup_runtime_by_type:", flush=True)
            for key, item in sorted(setup_runtime.items(), key=lambda pair: pair[1]["seconds"], reverse=True)[:top_n]:
                print(
                    f"    {key}: seconds={item['seconds']:.4f} gb={item['gb']:.4f}",
                    flush=True,
                )

        if copy_runtime:
            print("  [dynamic-offload-profile] copy_runtime_by_type:", flush=True)
            for name, item in sorted(copy_runtime.items(), key=lambda pair: pair[1]["seconds"], reverse=True)[:top_n]:
                print(
                    f"    {name}: calls={item['calls']} seconds={item['seconds']:.4f} gb={item['gb']:.4f}",
                    flush=True,
                )


def load_dynamic_offload_settings_from_env(
    *,
    execution_device: str | torch.device = "cuda:0",
    offload_device: str | torch.device = "cpu",
    target_module_classes: tuple[type[nn.Module], ...] = _DEFAULT_TARGET_MODULE_CLASSES,
    skip_modules_pattern: tuple[str, ...] = (),
    always_resident_modules_pattern: tuple[str, ...] | None = None,
    running_on_wsl: bool | None = None,
    environ: Mapping[str, str] | None = None,
    default_preset: str = "",
    component_policies: Mapping[str, Mapping[str, Any]] | None = None,
    component_policy_patterns: bool | None = None,
) -> DynamicOffloadSettings:
    env = os.environ if environ is None else environ
    is_wsl = is_wsl_environment() if running_on_wsl is None else running_on_wsl
    requested_preset = dynamic_offload_env_value("DDO_PRESET", default_preset, env).strip().lower()
    effective_preset = resolve_dynamic_offload_preset(requested_preset, running_on_wsl=is_wsl)

    def preset_env(name: str, default: str = "") -> str:
        return dynamic_offload_preset_env_value(
            name,
            default,
            requested_preset=requested_preset,
            effective_preset=effective_preset,
            running_on_wsl=is_wsl,
            environ=env,
        )

    resident_budget_key = "DDO_RESIDENT_MODULE_BUDGET_GB"
    resident_budget = float(preset_env(resident_budget_key, "0.0"))
    if resident_budget_key not in env:
        resident_budget = _PresetResidentModuleBudget(resident_budget)

    def preset_bool(name: str, default: str = "0") -> bool:
        return _parse_bool_value(preset_env(name, default))

    default_always_resident_patterns = _DEFAULT_ALWAYS_RESIDENT_MODULE_PATTERNS
    if always_resident_modules_pattern is not None:
        default_always_resident_patterns = always_resident_modules_pattern

    available_system_ram_override = preset_env("DDO_AVAILABLE_SYSTEM_RAM_GB", "").strip()
    available_system_ram_gb = (
        float(available_system_ram_override)
        if available_system_ram_override
        else round(get_available_system_ram_gb(), 4)
    )

    plan = preset_bool("DDO_PLAN")
    execution_mode = preset_env("DDO_EXECUTION_MODE", "plan").lower()
    requested_pin_cpu_memory = preset_bool("DDO_PIN_CPU_MEMORY")
    allow_pin_memory_fallback = preset_bool("DDO_ALLOW_PIN_MEMORY_FALLBACK", "1")
    disable_pin_on_wsl = preset_bool("DDO_DISABLE_PIN_ON_WSL", "1")
    effective_pin_cpu_memory = requested_pin_cpu_memory and not (is_wsl and disable_pin_on_wsl)
    load_safetensors_backend = preset_env("DDO_LOAD_SAFETENSORS_BACKEND", "").strip().lower()
    if not load_safetensors_backend:
        load_safetensors_backend = preset_env("DDO_SAFETENSORS_BACKEND", "").strip().lower()

    config = DynamicOffloadConfig(
        execution_device=execution_device,
        offload_device=offload_device,
        target_module_classes=target_module_classes,
        skip_modules_pattern=skip_modules_pattern,
        always_resident_modules_pattern=_parse_pattern_list_value(
            preset_env(
                "DDO_ALWAYS_RESIDENT_MODULE_PATTERNS",
                ",".join(default_always_resident_patterns),
            )
        ),
        small_tensor_threshold_bytes=int(preset_env("DDO_SMALL_TENSOR_THRESHOLD_KB", "1024")) * 1024,
        execution_mode=execution_mode,
        linear_runtime_strategy=preset_env("DDO_LINEAR_RUNTIME_STRATEGY", "functional").lower(),
        vmm_resident_weight_budget_gb=float(preset_env("DDO_VMM_RESIDENT_WEIGHT_BUDGET_GB", "0.0")),
        vmm_staging_buffer_gb=float(preset_env("DDO_VMM_STAGING_BUFFER_GB", "0.625")),
        vmm_windows_file_read_chunk_mb=int(preset_env("DDO_VMM_WINDOWS_FILE_READ_CHUNK_MB", "2")),
        vmm_virtual_host_transport=preset_bool("DDO_VMM_VIRTUAL_HOST_TRANSPORT", "0"),
        vmm_native_transport=preset_bool("DDO_VMM_NATIVE_TRANSPORT", "0"),
        vmm_source_cache_gb=float(preset_env("DDO_VMM_SOURCE_CACHE_GB", "0")),
        vmm_source_registered_gb=float(preset_env("DDO_VMM_SOURCE_REGISTERED_GB", "0")),
        vmm_module_pattern=preset_env("DDO_VMM_MODULE_PATTERN", r".*"),
        vmm_page_mb=int(preset_env("DDO_VMM_PAGE_MB", "0")),
        vmm_execution_unit_level=preset_env("DDO_VMM_EXECUTION_UNIT_LEVEL", "block_child").strip().lower(),
        vmm_source_dispatcher=preset_bool("DDO_VMM_SOURCE_DISPATCHER", "1"),
        vmm_dxgi_local_headroom_gb=float(preset_env("DDO_VMM_DXGI_LOCAL_HEADROOM_GB", "0")),
        vmm_execution_backing_reclaim=(
            execution_mode == "vmm_fast_runtime"
            and preset_bool("DDO_VMM_EXECUTION_BACKING_RECLAIM")
        ),
        vmm_dxgi_shared_headroom_gb=float(preset_env("DDO_VMM_DXGI_SHARED_HEADROOM_GB", "0")),
        vmm_dxgi_system_headroom_gb=float(preset_env("DDO_VMM_DXGI_SYSTEM_HEADROOM_GB", "0")),
        vmm_host_cache_gb=float(preset_env("DDO_VMM_HOST_CACHE_GB", "0")),
        vmm_native_source_cache_slot_mb=int(preset_env("DDO_VMM_NATIVE_SOURCE_CACHE_SLOT_MB", "0")),
        vmm_native_source_cache_slots=int(preset_env("DDO_VMM_NATIVE_SOURCE_CACHE_SLOTS", "0")),
        vmm_pin_source_weights=preset_bool("DDO_VMM_PIN_SOURCE_WEIGHTS", "0"),
        vmm_fault_fallback=preset_bool("DDO_VMM_FAULT_FALLBACK", "0"),
        pin_cpu_memory=effective_pin_cpu_memory,
        allow_pin_memory_fallback=allow_pin_memory_fallback,
        pin_cpu_workers=int(preset_env("DDO_PIN_CPU_WORKERS", "4")),
        cache_plan=preset_bool("DDO_CACHE_PLAN", "1"),
        cache_pinned_weights=preset_bool("DDO_CACHE_PINNED_WEIGHTS", "0"),
        pinned_weight_cache_namespace=preset_env("DDO_PINNED_WEIGHT_CACHE_NAMESPACE", ""),
        auto_budget_policy=preset_env("DDO_AUTO_BUDGET_POLICY", "off").lower(),
        max_resident_module_budget_gb=float(
            preset_env("DDO_MAX_RESIDENT_MODULE_BUDGET_GB", "6.0")
        ),
        auto_vram_headroom_gb=float(preset_env("DDO_AUTO_VRAM_HEADROOM_GB", "0.0")),
        profile_vram_headroom_gb=float(preset_env("DDO_PROFILE_VRAM_HEADROOM_GB", "1.0")),
        auto_full_pin_min_model_to_vram_ratio=float(
            preset_env("DDO_AUTO_FULL_PIN_MIN_MODEL_TO_VRAM_RATIO", "4.0")
        ),
        max_pin_weight_budget_gb=float(preset_env("DDO_MAX_PIN_WEIGHT_BUDGET_GB", "0.0")),
        available_system_ram_gb=available_system_ram_gb,
        system_ram_headroom_gb=float(preset_env("DDO_SYSTEM_RAM_HEADROOM_GB", "6.0")),
        pin_weight_budget_gb=float(preset_env("DDO_PIN_WEIGHT_BUDGET_GB", "0.0")),
        pin_weight_budget_ratio=float(preset_env("DDO_PIN_WEIGHT_BUDGET_RATIO", "0.0")),
        pin_weight_selection=preset_env("DDO_PIN_WEIGHT_SELECTION", "spread").lower(),
        resident_module_budget_gb=resident_budget,
        resident_module_patterns=_parse_pattern_list_value(preset_env("DDO_RESIDENT_MODULE_PATTERNS", "")),
        resident_module_selection=preset_env("DDO_RESIDENT_MODULE_SELECTION", "spread").lower(),
        load_safetensors_backend=load_safetensors_backend,
        verbose=preset_bool("DDO_VERBOSE", "0"),
        show_recovery_warns=preset_bool("DDO_SHOW_RECOVERY_WARNS", "0"),
        show_profile=preset_bool("DDO_SHOW_PROFILE", "0"),
    )
    return DynamicOffloadSettings(
        requested_preset=requested_preset,
        effective_preset=effective_preset,
        enabled=plan or execution_mode != "plan",
        plan=plan,
        config=config,
        requested_pin_cpu_memory=requested_pin_cpu_memory,
        effective_pin_cpu_memory=effective_pin_cpu_memory,
        disable_pin_on_wsl=disable_pin_on_wsl,
        running_on_wsl=is_wsl,
        component_policies=component_policies or {},
        component_policy_patterns=(
            _parse_bool_value(dynamic_offload_env_value("DDO_COMPONENT_POLICY_PATTERNS", "0", env))
            if component_policy_patterns is None
            else bool(component_policy_patterns)
        ),
    )


def apply_dynamic_offload(module: nn.Module, config: DynamicOffloadConfig | None = None) -> DynamicOffloadHook:
    config = config or DynamicOffloadConfig()
    if config.vmm_float8_weight_only:
        from .float8_loading import validate_float8_native_config

        validate_float8_native_config(config)
        if not getattr(module, "_ddo_float8_weight_only_loaded", False):
            raise ValueError("FP8 native runtime requires the explicit physical-source loader")
    registry = HookRegistry.check_if_exists_or_initialize(module)
    existing_hook = registry.get_hook(_DYNAMIC_OFFLOAD_HOOK)
    if existing_hook is not None:
        registry.remove_hook(_DYNAMIC_OFFLOAD_HOOK)
    hook = DynamicOffloadHook(config)
    registry.register_hook(hook, _DYNAMIC_OFFLOAD_HOOK)
    return hook


def _component_prefix(component: str) -> str:
    return re.sub(r"[^A-Z0-9]+", "_", component.upper()).strip("_") or "MODEL"


def component_policy_family(component: str) -> str:
    """Name family used by component policy patterns, like ComponentsManager name patterns.

    ``text_encoder*`` components use the text-encoder policy, ``*vae`` components
    use the VAE policy and every other component uses the denoiser
    (``transformer``) policy. The family comes from the component name declared
    by the pipeline, never from its class.
    """
    name = component.lower()
    if name.startswith("text_encoder"):
        return "text_encoder"
    if name.endswith("vae"):
        return "vae"
    return "transformer"


def _component_policy_prefixes(settings: DynamicOffloadSettings, component: str) -> tuple[str, ...]:
    prefix = _component_prefix(component)
    if not settings.component_policy_patterns:
        return (prefix,)
    family = _component_prefix(component_policy_family(component))
    return (prefix,) if family == prefix else (prefix, family)


def component_policy_report(settings: DynamicOffloadSettings, component: str) -> dict[str, Any]:
    """Describe which policy keys a component resolves through, for public reports."""
    explicit = bool(_component_policy(settings, component))
    prefixes = _component_policy_prefixes(settings, component)
    return {
        "component": component,
        "explicit_component_policy": explicit,
        "pattern_matching": settings.component_policy_patterns,
        "policy_family": component_policy_family(component) if settings.component_policy_patterns else None,
        "policy_prefixes": list(prefixes),
    }


def _component_policy(settings: DynamicOffloadSettings, component: str) -> Mapping[str, Any]:
    prefix = _component_prefix(component)
    candidates = (
        component,
        component.lower(),
        prefix,
        prefix.lower(),
    )
    for candidate in candidates:
        policy = settings.component_policies.get(candidate)
        if policy is not None:
            return policy
    return {}


def _policy_value(policy: Mapping[str, Any], name: str) -> Any:
    key = name.lower()
    candidates = (
        key,
        name,
        name.upper(),
        key.replace("_", "-"),
    )
    for candidate in candidates:
        if candidate in policy:
            return policy[candidate]
    return None


def _component_preset_value(
    settings: DynamicOffloadSettings,
    component: str,
    name: str,
    default: str = "",
    environ: Mapping[str, str] | None = None,
    *,
    allow_preset_policy: bool = True,
) -> str:
    policy_item = _policy_value(_component_policy(settings, component), name)
    if policy_item is not None:
        return str(policy_item)

    # The exact component name wins; with pattern matching its name family follows.
    prefixes = _component_policy_prefixes(settings, component)
    for prefix in prefixes:
        for candidate in (f"DDO_{prefix}_{name}", f"DDO_RUNNER_{prefix}_{name}"):
            value = settings.preset_value(candidate, "", environ)
            if value != "":
                return value
    if allow_preset_policy:
        component_policies = _PRESET_COMPONENT_POLICIES.get(settings.effective_preset, {})
        keys = [component.lower()]
        if settings.component_policy_patterns and component_policy_family(component) not in keys:
            keys.append(component_policy_family(component))
        for key in keys:
            preset_policy = component_policies.get(key, {})
            if name in preset_policy:
                return str(preset_policy[name])
        return default
    return default


def _component_preset_bool(
    settings: DynamicOffloadSettings,
    component: str,
    name: str,
    default: str = "0",
    environ: Mapping[str, str] | None = None,
) -> bool:
    return _parse_bool_value(_component_preset_value(settings, component, name, default, environ))


def enable_diffusers_group_offload(
    module: nn.Module,
    *,
    onload_device: str | torch.device = "cuda:0",
    offload_device: str | torch.device = "cpu",
    offload_type: str = "leaf_level",
    use_stream: bool = True,
    record_stream: bool = False,
    low_cpu_mem_usage: bool = True,
    num_blocks_per_group: int = 1,
    apply_hook: bool = True,
    record_event: Any | None = None,
    event_name: str = "setup_diffusers_group_offload",
) -> DiffusersGroupOffloadResult:
    """Apply the official Diffusers group offload helper with DDO-style reporting."""
    start = time.perf_counter()
    kwargs: dict[str, Any] = {
        "onload_device": torch.device(onload_device),
        "offload_device": torch.device(offload_device),
        "offload_type": offload_type,
        "use_stream": use_stream,
        "record_stream": record_stream,
        "low_cpu_mem_usage": low_cpu_mem_usage,
    }
    if offload_type == "block_level":
        kwargs["num_blocks_per_group"] = num_blocks_per_group

    if apply_hook:
        from diffusers.hooks import apply_group_offloading

        apply_group_offloading(module, **kwargs)

    event_payload = {
        "offload_type": offload_type,
        "use_stream": use_stream,
        "record_stream": record_stream,
        "low_cpu_mem_usage": low_cpu_mem_usage,
    }
    if offload_type == "block_level":
        event_payload["num_blocks_per_group"] = num_blocks_per_group

    if record_event is not None:
        record_event(event_name, time.perf_counter() - start, **event_payload)

    return DiffusersGroupOffloadResult(module=module, event_payload=event_payload)


def enable_offload(
    module: nn.Module,
    *,
    settings: DynamicOffloadSettings | None = None,
    config: DynamicOffloadConfig | None = None,
    component: str = "model",
    preset: str = "auto",
    route: str | None = None,
    group_offload: bool | None = None,
    dynamic_offload: bool | None = None,
    offload_type: str | None = None,
    use_stream: bool | None = None,
    record_stream: bool | None = None,
    group_low_cpu_mem_usage: bool | None = None,
    num_blocks_per_group: int | None = None,
    execution_device: str | torch.device = "cuda:0",
    offload_device: str | torch.device = "cpu",
    low_cpu_mem_usage: bool = True,
    running_on_wsl: bool | None = None,
    environ: Mapping[str, str] | None = None,
    use_environment: bool = True,
    apply_hook: bool = True,
    record_event: Any | None = None,
    dynamic_event_name: str | None = None,
    group_event_name: str | None = None,
    **config_overrides: Any,
) -> DynamicOffloadApplyResult:
    """Enable the offload route requested by DDO settings for one component."""
    if not use_environment:
        environ = {}
    if settings is None:
        settings = load_dynamic_offload_settings_from_env(
            execution_device=execution_device,
            offload_device=offload_device,
            running_on_wsl=running_on_wsl,
            environ=environ if use_environment else {},
            default_preset=preset,
        )

    explicit_runtime = config is not None or bool(config_overrides) or group_offload is not None or dynamic_offload is not None
    route_value = route or _component_preset_value(
        settings, component, "ROUTE", "auto", environ, allow_preset_policy=not explicit_runtime
    )
    route_value = route_value.strip().lower()
    if route_value in {"diffusers", "diffusers_group", "group", "group_offload"}:
        route_value = "diffusers_group_offload"
    elif route_value in {"dynamic", "ddo"}:
        route_value = "dynamic_offload"
    elif route_value in {"cuda", "standard", "none", "off"}:
        route_value = "none"

    group_enabled = (
        group_offload
        if group_offload is not None
        else _component_preset_bool(settings, component, "GROUP_OFFLOAD", "0", environ)
    )
    dynamic_setting = _component_preset_value(settings, component, "DYNAMIC_OFFLOAD", "", environ)
    dynamic_enabled = (
        dynamic_offload
        if dynamic_offload is not None
        else (_parse_bool_value(dynamic_setting) if dynamic_setting != "" else settings.enabled)
    )
    quantized_backend_payload = detect_quantized_backend_modules(module)

    if route_value == "linear_convolution":
        if quantized_backend_payload:
            raise ValueError("Convolution offload requires dense, non-quantized parameters")
        config = config or DynamicOffloadConfig(
            execution_device=execution_device,
            offload_device=offload_device,
            execution_mode="linear_runtime",
            linear_convolution_offload=True,
            pin_cpu_memory=True,
        )
        if not config.linear_convolution_offload:
            raise ValueError("linear_convolution route requires linear_convolution_offload=True in an explicit config")
        route_value = "dynamic_offload"

    if route_value == "auto":
        if group_enabled or (quantized_backend_payload and dynamic_enabled):
            route_value = "diffusers_group_offload"
        elif dynamic_enabled:
            route_value = "dynamic_offload"
        else:
            route_value = "none"

    if route_value != "dynamic_offload" and config_overrides.get("build_profile", (config or settings.config).build_profile):
        raise ValueError("Profile calibration requires the dynamic_offload route.")

    if route_value == "diffusers_group_offload":
        group_use_stream = (
            use_stream
            if use_stream is not None
            else _component_preset_bool(settings, component, "OFFLOAD_STREAM", "1", environ)
        )
        group_record_stream = (
            record_stream
            if record_stream is not None
            else _component_preset_bool(settings, component, "OFFLOAD_RECORD_STREAM", "0", environ)
        )
        if settings.running_on_wsl and settings.disable_pin_on_wsl and group_use_stream:
            group_use_stream = False
            group_record_stream = False

        resolved_offload_type = offload_type or _component_preset_value(settings, component, "OFFLOAD_TYPE", "leaf_level", environ)
        resolved_low_cpu_mem_usage = (
            group_low_cpu_mem_usage
            if group_low_cpu_mem_usage is not None
            else _component_preset_bool(
                settings,
                component,
                "OFFLOAD_LOW_CPU_MEM_USAGE",
                "1" if low_cpu_mem_usage else "0",
                environ,
            )
        )
        resolved_num_blocks = (
            num_blocks_per_group
            if num_blocks_per_group is not None
            else int(_component_preset_value(settings, component, "NUM_BLOCKS_PER_GROUP", "1", environ))
        )
        result = enable_diffusers_group_offload(
            module,
            onload_device=execution_device,
            offload_device=offload_device,
            offload_type=resolved_offload_type,
            use_stream=group_use_stream,
            record_stream=group_record_stream,
            low_cpu_mem_usage=resolved_low_cpu_mem_usage,
            num_blocks_per_group=resolved_num_blocks,
            apply_hook=apply_hook,
            record_event=record_event,
            event_name=group_event_name or f"setup_{component}_group_offload",
        )
        if quantized_backend_payload:
            result.event_payload["quantized_backend"] = quantized_backend_payload
        result.event_payload["component_policy"] = component_policy_report(settings, component)
        return DynamicOffloadApplyResult(
            module=result.module,
            hook=None,
            settings=settings,
            should_move_to_execution_device=False,
            event_payload=result.event_payload,
            route="diffusers_group_offload",
        )

    if route_value == "dynamic_offload":
        result = enable_dynamic_offload(
            module,
            component=component,
            settings=settings,
            config=config,
            execution_device=execution_device,
            offload_device=offload_device,
            apply_hook=apply_hook,
            record_event=record_event,
            event_name=dynamic_event_name or f"setup_{component}_dynamic_offload",
            **config_overrides,
        )
        result.route = "dynamic_offload"
        result.event_payload["component_policy"] = component_policy_report(settings, component)
        return result

    if route_value != "none":
        raise ValueError(
            f"Invalid offload route {route_value!r}. "
            "Valid values: auto, dynamic_offload, linear_convolution, diffusers_group_offload, none."
        )

    event_payload: dict[str, Any] = {"component_policy": component_policy_report(settings, component)}
    should_move = True
    if apply_hook:
        move_start = time.perf_counter()
        module.to(execution_device)
        move_seconds = time.perf_counter() - move_start
        should_move = False
        event_payload["unmanaged_module_moved_to_execution_device"] = str(execution_device)
        if record_event is not None:
            record_event(
                f"move_{component}_to_execution_device",
                move_seconds,
                route="none",
                execution_device=str(execution_device),
            )

    return DynamicOffloadApplyResult(
        module=module,
        hook=None,
        settings=settings,
        should_move_to_execution_device=should_move,
        event_payload=event_payload,
        route="none",
    )


def enable_pipeline_offload(
    pipeline: Any,
    *,
    settings: DynamicOffloadSettings | None = None,
    components: Mapping[str, nn.Module] | tuple[str, ...] | list[str] | None = None,
    preset: str = "auto",
    execution_device: str | torch.device = "cuda:0",
    offload_device: str | torch.device = "cpu",
    low_cpu_mem_usage: bool = True,
    running_on_wsl: bool | None = None,
    environ: Mapping[str, str] | None = None,
    use_environment: bool = True,
    apply_hook: bool = True,
    record_event: Any | None = None,
    **config_overrides: Any,
) -> dict[str, DynamicOffloadApplyResult]:
    """Apply DDO routing to modules exposed by a Diffusers-style pipeline.

    Each component is resolved through `enable_offload(...)`, so global presets,
    component policies, environment overrides, and quantized-backend compatibility
    all follow the same path. If a component resolves to the unmanaged `none`
    route, this high-level helper moves it to the execution device automatically.
    """
    if settings is None:
        settings = load_dynamic_offload_settings_from_env(
            execution_device=execution_device,
            offload_device=offload_device,
            running_on_wsl=running_on_wsl,
            environ=environ if use_environment else {},
            default_preset=preset,
        )

    if isinstance(components, Mapping):
        selected_components = components.items()
    else:
        component_names: tuple[str, ...]
        if components is not None:
            component_names = tuple(components)
        else:
            pipeline_components = getattr(pipeline, "components", None)
            if isinstance(pipeline_components, Mapping):
                component_names = tuple(pipeline_components)
            else:
                component_names = (
                    "text_encoder",
                    "text_encoder_2",
                    "transformer",
                    "unet",
                    "vae",
                )

        selected_components = (
            (name, getattr(pipeline, name))
            for name in component_names
            if isinstance(getattr(pipeline, name, None), nn.Module)
        )

    results: dict[str, DynamicOffloadApplyResult] = {}
    for component_name, component_module in selected_components:
        if not isinstance(component_module, nn.Module):
            continue
        result = enable_offload(
            component_module,
            settings=settings,
            component=component_name,
            execution_device=execution_device,
            offload_device=offload_device,
            low_cpu_mem_usage=low_cpu_mem_usage,
            environ=environ if use_environment else {},
            apply_hook=apply_hook,
            record_event=record_event,
            **config_overrides,
        )
        if apply_hook and result.should_move_to_execution_device:
            result.module.to(execution_device)
            result.should_move_to_execution_device = False
            result.event_payload["unmanaged_module_moved_to_execution_device"] = str(execution_device)
        results[component_name] = result
    return results


def enable_dynamic_offload(
    module: nn.Module,
    *,
    component: str = "model",
    settings: DynamicOffloadSettings | None = None,
    config: DynamicOffloadConfig | None = None,
    preset: str = "auto",
    execution_device: str | torch.device = "cuda:0",
    offload_device: str | torch.device = "cpu",
    target_module_classes: tuple[type[nn.Module], ...] = _DEFAULT_TARGET_MODULE_CLASSES,
    skip_modules_pattern: tuple[str, ...] = (),
    always_resident_modules_pattern: tuple[str, ...] | None = None,
    running_on_wsl: bool | None = None,
    environ: Mapping[str, str] | None = None,
    use_environment: bool = True,
    apply_hook: bool = True,
    record_event: Any | None = None,
    event_name: str = "setup_dynamic_offload",
    **config_overrides: Any,
) -> DynamicOffloadApplyResult:
    """Resolve DDO settings, optionally apply the hook, and return the prepared module.

    This is the high-level, Diffusers-style entry point. Environment variables are
    read by default for CLI/runner use, while explicit keyword overrides always
    take precedence over preset and environment values.
    """
    start = time.perf_counter()
    if settings is None:
        settings = load_dynamic_offload_settings_from_env(
            execution_device=execution_device,
            offload_device=offload_device,
            target_module_classes=target_module_classes,
            skip_modules_pattern=skip_modules_pattern,
            always_resident_modules_pattern=always_resident_modules_pattern,
            running_on_wsl=running_on_wsl,
            environ=environ if use_environment else {},
            default_preset=preset,
        )

    explicit_config = config is not None or bool(config_overrides)
    effective_config = config or settings.config
    if config_overrides:
        unknown = sorted(set(config_overrides) - set(DynamicOffloadConfig.__dataclass_fields__))
        if unknown:
            raise TypeError(f"Unknown DynamicOffloadConfig override(s): {', '.join(unknown)}")
        effective_config = replace(effective_config, **config_overrides)

    # An SDNQ layer is often also an ``nn.Linear`` subclass.  It must not
    # enter the dense functional runtime: that path materializes its weight as
    # BF16 and loses the backend-owned forward.  Switch before profile setup so
    # profile calibration and normal execution share the SDNQ runtime.
    quantized_backend_payload = detect_quantized_backend_modules(module)
    if quantized_backend_payload and effective_config.execution_mode.lower() == "linear_runtime":
        effective_config = replace(effective_config, execution_mode="sdnq_runtime")

    if effective_config is not settings.config:
        settings = replace(
            settings,
            config=effective_config,
            enabled=explicit_config or settings.plan or effective_config.execution_mode.lower() != "plan",
            effective_pin_cpu_memory=effective_config.pin_cpu_memory,
        )

    from .profiles import _NamedProfile

    profile = _NamedProfile(module, effective_config, component=component)
    effective_config = profile.prepare()
    if effective_config is not settings.config:
        settings = replace(settings, config=effective_config)

    hook = None
    event_payload: dict[str, Any] = {}
    quantized_backend_payload = detect_quantized_backend_modules(module)
    if apply_hook and settings.enabled:
        hook = apply_dynamic_offload(module, effective_config)
        profile.attach_hook(hook)
        event_payload = build_dynamic_offload_event_payload(settings, hook.state, effective_config)
    if quantized_backend_payload:
        event_payload["quantized_backend"] = quantized_backend_payload

    elapsed = time.perf_counter() - start
    if record_event is not None:
        record_event(event_name, elapsed, **event_payload)

    return DynamicOffloadApplyResult(
        module=module,
        hook=hook,
        settings=settings,
        should_move_to_execution_device=hook is None or effective_config.execution_mode.lower() == "plan",
        event_payload=event_payload,
        _profile=profile,
    )


@contextlib.contextmanager
def _temporary_safetensors_backend(backend: str):
    """Apply an optional backend and report the actual local files opened."""
    opened_files: set[Path] = set()
    backend = backend.strip().lower()
    if backend and backend not in {"mmap", "pread"}:
        raise ValueError("DynamicOffloadConfig.load_safetensors_backend must be '', 'mmap', or 'pread'")

    try:
        import safetensors
        import safetensors.torch
    except ImportError:
        yield opened_files
        return

    original_safe_open = safetensors.safe_open
    original_torch_load_file = safetensors.torch.load_file

    def safe_open_with_backend(filename, framework, device=None, **kwargs):
        with contextlib.suppress(OSError, TypeError):
            opened_files.add(Path(filename).resolve())
        if backend:
            kwargs.setdefault("backend", backend)
        if device is None:
            return original_safe_open(filename, framework=framework, **kwargs)
        return original_safe_open(filename, framework=framework, device=device, **kwargs)

    def torch_load_file_with_backend(filename, device="cpu", **kwargs):
        with contextlib.suppress(OSError, TypeError):
            opened_files.add(Path(filename).resolve())
        if backend:
            kwargs.setdefault("backend", backend)
        return original_torch_load_file(filename, device=device, **kwargs)

    safetensors.safe_open = safe_open_with_backend
    safetensors.torch.load_file = torch_load_file_with_backend

    patched_modules: list[tuple[Any, str, Any]] = []
    for module_name in (
        "accelerate.utils.modeling",
        "transformers.modeling_utils",
        "diffusers.models.model_loading_utils",
    ):
        try:
            imported_module = __import__(module_name, fromlist=["_"])
        except ImportError:
            continue
        if getattr(imported_module, "safe_open", None) is original_safe_open:
            imported_module.safe_open = safe_open_with_backend
            patched_modules.append((imported_module, "safe_open", original_safe_open))
        if getattr(imported_module, "safe_load_file", None) is original_torch_load_file:
            imported_module.safe_load_file = torch_load_file_with_backend
            patched_modules.append((imported_module, "safe_load_file", original_torch_load_file))

    try:
        yield opened_files
    finally:
        for imported_module, attr_name, original_value in reversed(patched_modules):
            setattr(imported_module, attr_name, original_value)
        safetensors.safe_open = original_safe_open
        safetensors.torch.load_file = original_torch_load_file


def _safetensor_file_slices(paths: list[Path], *, diagnostics=None) -> dict[str, Any]:
    """Read local safetensors headers without materializing any tensor payload."""
    from .vmm_weight_store import SafetensorFileSlice

    result: dict[str, SafetensorFileSlice] = {}
    ambiguous = set()
    diagnostics = diagnostics if diagnostics is not None else {}
    diagnostics.update(invalid_files=0, invalid_entries=0, ambiguous_key_count=0)
    for checkpoint in paths:
        if checkpoint.suffix != ".safetensors" or not checkpoint.is_file():
            continue
        try:
            file_size = checkpoint.stat().st_size
            with checkpoint.open("rb") as source:
                header_size = int.from_bytes(source.read(8), "little")
                if header_size <= 0 or header_size > min(file_size - 8, 100 * 1024**2):
                    diagnostics["invalid_files"] += 1
                    continue
                header = json.loads(source.read(header_size))
            data_start = 8 + header_size
        except (OSError, ValueError, json.JSONDecodeError):
            diagnostics["invalid_files"] += 1
            continue
        if not isinstance(header, dict):
            diagnostics["invalid_files"] += 1
            continue
        for tensor_name, entry in header.items():
            if tensor_name == "__metadata__" or not isinstance(entry, dict):
                if tensor_name != "__metadata__":
                    diagnostics["invalid_entries"] += 1
                continue
            offsets = entry.get("data_offsets")
            if not isinstance(offsets, list) or len(offsets) != 2:
                diagnostics["invalid_entries"] += 1
                continue
            start, end = offsets
            if type(start) is not int or type(end) is not int or start < 0 or end < start or data_start + end > file_size:
                diagnostics["invalid_entries"] += 1
                continue
            shape, dtype = entry.get("shape"), entry.get("dtype")
            if not isinstance(shape, list) or any(type(size) is not int or size < 0 for size in shape) or not isinstance(dtype, str):
                diagnostics["invalid_entries"] += 1
                continue
            descriptor = SafetensorFileSlice(checkpoint, data_start + start, end - start, tuple(shape), dtype)
            if tensor_name in ambiguous:
                continue
            if tensor_name in result and result[tensor_name] != descriptor:
                ambiguous.add(tensor_name)
                del result[tensor_name]
                continue
            result[tensor_name] = descriptor
    # A duplicate checkpoint key may also alias a different parameter name.
    # Do not publish partial provenance from an ambiguous shard set.
    diagnostics["ambiguous_key_count"] = len(ambiguous)
    return {} if ambiguous else result


def _attach_safetensor_file_slices(module: nn.Module, paths: list[Path], *, key_mapping=None) -> tuple[int, int]:
    """Associate loaded parameter storage with its original safetensors bytes.

    This metadata is intentionally private to the optional VMM runtime.  It
    leaves Diffusers/Transformers loader semantics and normal CPU tensors
    unchanged.
    """
    from .weight_source_metadata import associate_source_metadata

    if getattr(module, "_ddo_safetensor_slices", None) is not None:
        raise RuntimeError("Source descriptors are already associated; close their lifecycle before rebinding")
    diagnostics = {}
    available = _safetensor_file_slices(paths, diagnostics=diagnostics)
    if not available:
        if paths:
            module._ddo_safetensor_slice_summary = {
                "bound": 0, "available": 0, "resolver": "no_valid_source_metadata",
                "header": diagnostics, "rejected_storage_groups": 0,
                "missing_storage_groups": 0, "ineligible_parameter_aliases": 0,
            }
        return 0, 0
    registry, summary = associate_source_metadata(module, available, key_mapping=key_mapping)
    summary["header"] = diagnostics
    bound = registry.descriptor_count
    module._ddo_safetensor_slice_summary = summary
    if bound:
        module._ddo_safetensor_slices = registry
    return bound, len(available)


def from_pretrained_with_dynamic_offload(
    pretrained_model_name_or_path: str | os.PathLike[str],
    *,
    model_loader: Any | None = None,
    dynamic_offload_config: DynamicOffloadConfig | None = None,
    apply_dynamic: bool = False,
    profile_name: str | None = None,
    build_profile: bool | None = None,
    **from_pretrained_kwargs: Any,
) -> DynamicOffloadLoadResult:
    if model_loader is None:
        from diffusers import AutoModel

        model_loader = AutoModel
    from_pretrained = getattr(model_loader, "from_pretrained", model_loader)
    config = dynamic_offload_config or DynamicOffloadConfig()
    if profile_name is not None:
        config = replace(config, profile_name=profile_name)
    if build_profile is not None:
        config = replace(config, build_profile=build_profile)
    if (config.profile_name or config.build_profile) and not apply_dynamic:
        raise ValueError("Pass profile options to enable_offload after staged loading, or set apply_dynamic=True.")
    if config.vmm_float8_weight_only:
        from .float8_loading import load_float8_component_cpu, validate_float8_native_config

        validate_float8_native_config(config)
        allowed = {"subfolder", "torch_dtype", "low_cpu_mem_usage", "local_files_only"}
        if set(from_pretrained_kwargs) - allowed:
            raise ValueError("FP8 native loading only supports local component loading without device maps or key remapping")
        if from_pretrained_kwargs.get("torch_dtype", torch.bfloat16) != torch.bfloat16:
            raise ValueError("FP8 weight-only requires logical BF16")
        checkpoint = Path(pretrained_model_name_or_path)
        if from_pretrained_kwargs.get("subfolder"):
            checkpoint /= from_pretrained_kwargs["subfolder"]
        module = load_float8_component_cpu(checkpoint, model_loader)
        opened_safetensor_files = []
    else:
        with _temporary_safetensors_backend(config.load_safetensors_backend) as opened_safetensor_files:
            module = from_pretrained(pretrained_model_name_or_path, **from_pretrained_kwargs)
    # Preserve only file offsets for a local checkpoint.  Normal presets do
    # not consume this metadata; VMM can later refill its bounded pinned ring
    # directly from those file slices instead of copying materialized CPU
    # tensors into it.
    checkpoint_directory = Path(pretrained_model_name_or_path)
    subfolder = from_pretrained_kwargs.get("subfolder")
    if isinstance(subfolder, str) and subfolder:
        checkpoint_directory /= subfolder
    fallback_files = list(checkpoint_directory.glob("*.safetensors")) if checkpoint_directory.is_dir() else []
    source_files = list(opened_safetensor_files) or fallback_files
    if not config.vmm_float8_weight_only:
        _attach_safetensor_file_slices(module, source_files, key_mapping=from_pretrained_kwargs.get("key_mapping"))
    if not apply_dynamic:
        return DynamicOffloadLoadResult(module=module)

    from .profiles import _NamedProfile

    profile = _NamedProfile(module, config)
    config = profile.prepare()
    hook = apply_dynamic_offload(module, config)
    profile.attach_hook(hook)
    return DynamicOffloadLoadResult(
        module=module,
        hook=hook,
        should_move_to_execution_device=config.execution_mode.lower() == "plan",
        _profile=profile,
    )


def remove_dynamic_offload(module: nn.Module, recurse: bool = True) -> None:
    if hasattr(module, "_diffusers_hook"):
        module._diffusers_hook.remove_hook(_DYNAMIC_OFFLOAD_HOOK, recurse=recurse)


def get_dynamic_offload_state(module: nn.Module) -> DynamicOffloadState | None:
    if not hasattr(module, "_diffusers_hook"):
        return None
    hook = module._diffusers_hook.get_hook(_DYNAMIC_OFFLOAD_HOOK)
    if hook is None:
        return None
    return hook.state


def clear_dynamic_offload_plan_cache() -> None:
    with _DYNAMIC_OFFLOAD_PLAN_CACHE_LOCK:
        _DYNAMIC_OFFLOAD_PLAN_CACHE.clear()


def clear_dynamic_offload_pinned_tensor_cache() -> None:
    with _DYNAMIC_OFFLOAD_PINNED_TENSOR_CACHE_LOCK:
        _DYNAMIC_OFFLOAD_PINNED_TENSOR_CACHE.clear()


def build_dynamic_offload_plan(module: nn.Module, config: DynamicOffloadConfig) -> DynamicOffloadState:
    if not config.cache_plan:
        state = _build_dynamic_offload_plan_uncached(module, config)
        state.planner_decisions["plan_cache"] = "disabled"
        return state

    cache_key = _dynamic_offload_plan_cache_key(module, config)
    with _DYNAMIC_OFFLOAD_PLAN_CACHE_LOCK:
        cached_state = _DYNAMIC_OFFLOAD_PLAN_CACHE.get(cache_key)
    if cached_state is not None:
        state = cached_state.clone_for_runtime()
        state.planner_decisions["plan_cache"] = "hit"
        return state

    state = _build_dynamic_offload_plan_uncached(module, config)
    state.resolved_resident_module_patterns = [
        pattern.pattern for pattern in _resolve_resident_module_patterns(module, config)
    ]
    state.planner_decisions["plan_cache"] = "miss"
    with _DYNAMIC_OFFLOAD_PLAN_CACHE_LOCK:
        _DYNAMIC_OFFLOAD_PLAN_CACHE[cache_key] = state.clone_for_runtime()
    return state


def _build_dynamic_offload_plan_uncached(module: nn.Module, config: DynamicOffloadConfig) -> DynamicOffloadState:
    state = DynamicOffloadState()
    skip_patterns = tuple(re.compile(pattern) for pattern in config.skip_modules_pattern)
    resident_patterns = tuple(re.compile(pattern) for pattern in config.always_resident_modules_pattern)

    for module_name, submodule in module.named_modules():
        if module_name == "":
            continue
        if skip_patterns and any(pattern.search(module_name) for pattern in skip_patterns):
            continue
        if not isinstance(submodule, config.target_module_classes):
            continue

        state.module_count += 1
        module_resident = bool(resident_patterns and any(pattern.search(module_name) for pattern in resident_patterns))
        for tensor_name, tensor in _iter_local_tensors(submodule):
            placement = _classify_tensor(tensor, module_resident, config.small_tensor_threshold_bytes)
            entry = DynamicOffloadPlanEntry(
                module_name=module_name,
                module_type=submodule.__class__.__name__,
                tensor_name=tensor_name,
                shape=tuple(tensor.shape),
                dtype=str(tensor.dtype),
                device=str(tensor.device),
                bytes=_tensor_size_bytes(tensor),
                placement=placement,
            )
            state.entries.append(entry)
            state.total_bytes += entry.bytes
            state.bytes_by_placement[placement] = state.bytes_by_placement.get(placement, 0) + entry.bytes

    return state


def _dynamic_offload_plan_cache_key(module: nn.Module, config: DynamicOffloadConfig) -> tuple[Any, ...]:
    return (
        module.__class__.__module__,
        module.__class__.__qualname__,
        tuple(cls.__module__ + "." + cls.__qualname__ for cls in config.target_module_classes),
        tuple(config.skip_modules_pattern),
        tuple(config.always_resident_modules_pattern),
        tuple(config.resident_module_patterns),
        int(config.small_tensor_threshold_bytes),
        _dynamic_offload_plan_structure_signature(module, config),
    )


def _dynamic_offload_plan_structure_signature(
    module: nn.Module,
    config: DynamicOffloadConfig,
) -> tuple[tuple[Any, ...], ...]:
    skip_patterns = tuple(re.compile(pattern) for pattern in config.skip_modules_pattern)
    signature: list[tuple[Any, ...]] = []
    for module_name, submodule in module.named_modules():
        if module_name == "":
            continue
        if skip_patterns and any(pattern.search(module_name) for pattern in skip_patterns):
            continue
        if not isinstance(submodule, config.target_module_classes):
            continue
        tensor_signature = tuple(
            (
                tensor_name,
                tuple(tensor.shape),
                str(tensor.dtype),
                str(tensor.device),
                tensor.numel(),
                tensor.element_size(),
            )
            for tensor_name, tensor in _iter_local_tensors(submodule)
        )
        signature.append(
            (
                module_name,
                submodule.__class__.__module__,
                submodule.__class__.__qualname__,
                tensor_signature,
            )
        )
    return tuple(signature)


def _iter_local_tensors(module: nn.Module):
    for name, parameter in module.named_parameters(recurse=False):
        yield name, parameter.data
    for name, buffer in module.named_buffers(recurse=False):
        yield name, buffer.data


def _resolve_resident_module_patterns(
    module: nn.Module,
    config: DynamicOffloadConfig,
) -> tuple[re.Pattern[str], ...]:
    raw_patterns = tuple(pattern.strip() for pattern in config.resident_module_patterns if pattern.strip())
    explicit_patterns = tuple(pattern for pattern in raw_patterns if pattern.lower() != "auto")
    compiled_patterns = [re.compile(pattern) for pattern in explicit_patterns]
    if not any(pattern.lower() == "auto" for pattern in raw_patterns):
        return tuple(compiled_patterns)

    inferred_patterns = _infer_repeated_resident_module_patterns(module, config)
    return (*compiled_patterns, *inferred_patterns)


def _infer_repeated_resident_module_patterns(
    module: nn.Module,
    config: DynamicOffloadConfig,
) -> tuple[re.Pattern[str], ...]:
    skip_patterns = tuple(re.compile(pattern) for pattern in config.skip_modules_pattern)
    repeated_module_pattern = re.compile(r"^(.+)\.(\d+)$")
    groups: dict[str, list[tuple[str, int]]] = {}

    for module_name, submodule in module.named_modules():
        match = repeated_module_pattern.match(module_name)
        if match is None:
            continue
        if skip_patterns and any(pattern.search(module_name) for pattern in skip_patterns):
            continue
        target_bytes = _target_module_size_bytes(submodule, config.target_module_classes)
        if target_bytes <= 0:
            continue
        groups.setdefault(match.group(1), []).append((module_name, target_bytes))

    candidates = [
        (prefix, members, sum(member_bytes for _, member_bytes in members))
        for prefix, members in groups.items()
        if len(members) >= 2
    ]
    if not candidates:
        return ()

    prefix, _, _ = max(candidates, key=lambda item: (item[2], len(item[1])))
    return (re.compile(rf"^{re.escape(prefix)}\.\d+$"),)


def _classify_tensor(tensor: torch.Tensor, module_resident: bool, small_tensor_threshold_bytes: int) -> str:
    if module_resident:
        return "resident_module"
    if _tensor_size_bytes(tensor) <= small_tensor_threshold_bytes:
        return "resident_small"
    return "streamed_large"


def _module_size_bytes(module: nn.Module) -> int:
    size = sum(_tensor_size_bytes(parameter.data) for parameter in module.parameters(recurse=True))
    size += sum(_tensor_size_bytes(buffer.data) for buffer in module.buffers(recurse=True))
    return size


def _target_module_size_bytes(module: nn.Module, target_module_classes: tuple[type[nn.Module], ...]) -> int:
    size = 0
    for submodule in module.modules():
        if not isinstance(submodule, target_module_classes):
            continue
        size += sum(_tensor_size_bytes(parameter.data) for parameter in submodule.parameters(recurse=False))
        size += sum(_tensor_size_bytes(buffer.data) for buffer in submodule.buffers(recurse=False))
    return size


def _is_module_descendant(module_name: str, parent_name: str) -> bool:
    return module_name.startswith(f"{parent_name}.")


def _spread_order(items: list[tuple[str, Any, int]], budget_bytes: int) -> list[tuple[str, Any, int]]:
    if len(items) <= 2:
        return items
    average_bytes = max(1, sum(item[2] for item in items) // len(items))
    target_count = max(1, min(len(items), budget_bytes // average_bytes))
    if target_count == 1:
        spread_indices = [len(items) // 2]
    else:
        spread_indices = [
            round(position * (len(items) - 1) / (target_count - 1))
            for position in range(target_count)
        ]
    seen = set()
    ordered: list[tuple[str, nn.Linear, int]] = []
    for index in spread_indices:
        if index not in seen:
            seen.add(index)
            ordered.append(items[index])
    for index, item in enumerate(items):
        if index not in seen:
            ordered.append(item)
    return ordered


def _largest_first_order(items: list[tuple[str, Any, int]]) -> list[tuple[str, Any, int]]:
    return sorted(items, key=lambda item: item[2], reverse=True)


def _tensor_size_bytes(tensor: torch.Tensor) -> int:
    return tensor.numel() * tensor.element_size()
