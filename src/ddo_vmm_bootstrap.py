"""Fresh-process bootstrap for the experimental native VMM backend.

This module deliberately has no dependency on :mod:`torch` or the DDO package.
Import it as the first executable action in a VMM-fast runner, so the child can
install the native allocator before the runner imports Torch or Diffusers.
"""

from __future__ import annotations

import os
import logging
from importlib.util import find_spec
import subprocess
import sys
from pathlib import Path
from typing import Mapping, Sequence

_CHILD_MARKER = "DDO_VMM_FAST_CHILD"
_BOOTSTRAP = """
from ddo_vmm_bootstrap import configure_bootstrap_logging
configure_bootstrap_logging()
from ddo_vmm_allocator.torch_allocator import install_pytorch_vmm_allocator
import runpy
import sys
from pathlib import Path

install_pytorch_vmm_allocator()
target = sys.argv[1]
sys.path.insert(0, str(Path(target).resolve().parent))
sys.argv = [target, *sys.argv[2:]]
runpy.run_path(target, run_name='__main__')
"""


class _TorchImportNoticeFilter(logging.Filter):
    def filter(self, record):
        message = record.getMessage()
        return not (record.levelno == logging.WARNING
                    and message.startswith(("<enum 'KernelPreference'> is an Enum subclass",
                                            "<enum 'ScaleCalculationMode'> is an Enum subclass"))
                    and "register_constant() on Enum subclasses is deprecated" in message)


def configure_bootstrap_logging():
    """Hide two known dependency notices before allocator/Torch imports."""
    logger = logging.getLogger("torch.utils._pytree")
    if not any(isinstance(item, _TorchImportNoticeFilter) for item in logger.filters):
        logger.addFilter(_TorchImportNoticeFilter())


def vmm_fast_requested(argv: Sequence[str] | None = None, *, default_backend: str = "linear") -> bool:
    """Return whether a runner invocation selects the native VMM route.

    It reads only the two public runner arguments before CUDA-owning imports.
    The protected NVMe baseline and linear routes stay in the original process.
    """
    arguments = list(sys.argv[1:] if argv is None else argv)
    backend = default_backend
    preset = "auto"
    for index, argument in enumerate(arguments):
        if argument.startswith("--ddo-backend="):
            backend = argument.partition("=")[2]
        elif argument == "--ddo-backend" and index + 1 < len(arguments):
            backend = arguments[index + 1]
        elif argument.startswith("--ddo-preset="):
            preset = argument.partition("=")[2]
        elif argument == "--ddo-preset" and index + 1 < len(arguments):
            preset = arguments[index + 1]
    return backend.strip().lower() == "vmm" and preset.strip().lower() == "auto"


def _default_allocator_root() -> Path | None:
    """Find the checked-out optional allocator without importing it."""
    candidate = Path(__file__).resolve().parents[1] / "ddo-vmm-allocator"
    return candidate if candidate.is_dir() else None


def _installed_allocator_root() -> Path | None:
    """Locate a top-level adapter package without importing it or CUDA."""
    try:
        spec = find_spec("ddo_vmm_allocator")
    except (ImportError, ValueError):
        return None
    if spec is None or spec.origin is None or not spec.submodule_search_locations:
        return None
    return Path(spec.origin).resolve().parent


def _discover_library(checkout: Path | None, package: Path | None) -> Path | None:
    """Use conventional build or platform package paths, never scan candidates."""
    if sys.platform == "win32":
        builds = ("build/Release/ddo_vmm.dll",)
        packaged = "native/win32/ddo_vmm.dll"
    elif sys.platform == "linux":
        builds = ("build-linux/libddo_vmm.so", "build/libddo_vmm.so")
        packaged = "native/linux/libddo_vmm.so"
    else:
        return None
    candidates = [checkout / name for name in builds] if checkout is not None else []
    if package is not None:
        candidates.append(package / packaged)
    return next((path for path in candidates if path.is_file()), None)


DEFAULT_ALLOCATOR_CACHE_MIB = 4096
DEFAULT_GROWABLE_RESERVE_GIB = 8
_MAX_GROWABLE_RESERVE_GIB = 64

# WDDM local-budget ceiling of the native pool. "auto" applies it on Windows
# and never on Linux (no WDDM paging there); "on" requires it; "off" disables it.
LOCAL_BUDGET_CEILING_ARGUMENT = "--ddo-vmm-local-budget-ceiling"
LOCAL_BUDGET_CEILING_ENVIRONMENT = "DDO_VMM_LOCAL_BUDGET_CEILING"
LOCAL_BUDGET_CEILING_MODES = ("auto", "on", "off")
DEFAULT_LOCAL_BUDGET_CEILING = "auto"


def local_budget_ceiling_requested(argv: Sequence[str] | None = None,
                                   environ: Mapping[str, str] | None = None) -> str:
    """Return the requested ceiling mode: runner argument, environment, then "auto".

    Reads only the public runner argument before CUDA-owning imports, like
    :func:`vmm_fast_requested`. Invalid values are refused, never ignored.
    """
    arguments = list(sys.argv[1:] if argv is None else argv)
    environment = os.environ if environ is None else environ
    value = None
    for index, argument in enumerate(arguments):
        if argument.startswith(LOCAL_BUDGET_CEILING_ARGUMENT + "="):
            value = argument.partition("=")[2]
        elif argument == LOCAL_BUDGET_CEILING_ARGUMENT:
            if index + 1 >= len(arguments):
                raise ValueError(f"{LOCAL_BUDGET_CEILING_ARGUMENT} requires a value")
            value = arguments[index + 1]
    if value is None:
        value = environment.get(LOCAL_BUDGET_CEILING_ENVIRONMENT, "") or DEFAULT_LOCAL_BUDGET_CEILING
    value = value.strip().lower()
    if value not in LOCAL_BUDGET_CEILING_MODES:
        raise ValueError(f"local budget ceiling must be one of {LOCAL_BUDGET_CEILING_MODES}, got {value!r}")
    return value


def ensure_vmm_fast_process(
    *,
    library_path: str | os.PathLike[str] | None = None,
    allocator_cache_mib: int = DEFAULT_ALLOCATOR_CACHE_MIB,
    segmented_pool: bool = True,
    growable_reserve_gib: int = DEFAULT_GROWABLE_RESERVE_GIB,
    show_recovery_warns: bool | None = None,
    local_budget_ceiling: str | None = None,
    argv: Sequence[str] | None = None,
    environ: Mapping[str, str] | None = None,
) -> None:
    """Run this script under the native allocator or exit the parent process.

    Call this as the first executable statement of a VMM-fast runner. In the
    child this function is a no-op. Discover a conventional checkout build or
    platform-packaged binary automatically. Explicit paths and the environment
    override discovery for diagnostics; missing binaries are never downloaded
    or built during execution.

    The child allocator is configured cold, before CUDA initialization:
    ``allocator_cache_mib`` bounds idle cached device memory,
    ``segmented_pool`` enables automatic segmented pool owners and
    ``growable_reserve_gib`` sizes one growable shared owner (0 disables it).
    The defaults are the settings validated for the native route; a binary
    without the segmented pool exports is refused, never silently downgraded.
    ``local_budget_ceiling`` ("auto", "on", "off"; ``None`` reads the runner's
    ``--ddo-vmm-local-budget-ceiling``, then ``DDO_VMM_LOCAL_BUDGET_CEILING``,
    then "auto") keeps new device backing below the Windows DXGI local budget,
    so WDDM does not page device memory to system memory. The budget is
    observed at run time for each card; "auto" never applies it on Linux.
    The reserve below the budget comes from ``DDO_VMM_LOCAL_BUDGET_RESERVE_MIB``
    (default 256) when set.
    """
    environment = os.environ if environ is None else environ
    if environment.get(_CHILD_MARKER) == "1":
        return
    if show_recovery_warns is None:
        value = environment.get("DDO_SHOW_RECOVERY_WARNS", "0").strip().lower()
        if value not in ("0", "1", "false", "true", "no", "yes", "off", "on"):
            raise ValueError("DDO_SHOW_RECOVERY_WARNS must be a boolean")
        show_recovery_warns = value in ("1", "true", "yes", "on")
    if type(show_recovery_warns) is not bool:
        raise ValueError("show_recovery_warns must be a boolean")
    if allocator_cache_mib < 0:
        raise ValueError("allocator_cache_mib must be non-negative")
    if isinstance(growable_reserve_gib, bool) or not isinstance(growable_reserve_gib, int):
        raise ValueError("growable_reserve_gib must be an integer")
    if not 0 <= growable_reserve_gib <= _MAX_GROWABLE_RESERVE_GIB:
        raise ValueError(f"growable_reserve_gib must be within [0, {_MAX_GROWABLE_RESERVE_GIB}]")
    if growable_reserve_gib and not segmented_pool:
        raise ValueError("growable_reserve_gib requires segmented_pool")
    if local_budget_ceiling is None:
        arguments_only = list(sys.argv[1:] if argv is None else argv[1:])
        local_budget_ceiling = local_budget_ceiling_requested(arguments_only, environment)
    elif local_budget_ceiling not in LOCAL_BUDGET_CEILING_MODES:
        raise ValueError(f"local_budget_ceiling must be one of {LOCAL_BUDGET_CEILING_MODES}")
    torch_module = sys.modules.get("torch")
    if torch_module is not None and torch_module.cuda.is_initialized():
        raise RuntimeError("vmm_fast bootstrap must run before CUDA is initialized")

    arguments = list(sys.argv if argv is None else argv)
    if not arguments or not arguments[0]:
        raise RuntimeError("VMM bootstrap requires a runner script in argv[0]")
    target = Path(arguments[0]).resolve(strict=True)
    root = _default_allocator_root()
    package = _installed_allocator_root()
    library = library_path or environment.get("DDO_VMM_LIBRARY_PATH")
    if not library:
        library = _discover_library(root, package)
    if not library:
        raise RuntimeError(
            "vmm_fast requires a platform native binary: install an allocator package "
            "containing its binary or build the checkout's conventional native target. "
            "For diagnostics, it requires DDO_VMM_LIBRARY_PATH or an explicit library_path."
        )
    library = str(Path(library).resolve(strict=True))

    if root is None and package is None:
        raise RuntimeError("vmm_fast requires the ddo-vmm-allocator submodule or installed package")
    child_environment = dict(environment)
    child_environment[_CHILD_MARKER] = "1"
    child_environment["DDO_SHOW_RECOVERY_WARNS"] = "1" if show_recovery_warns else "0"
    child_environment["DDO_VMM_LIBRARY_PATH"] = library
    child_environment["DDO_VMM_TORCH_CACHE_MIB"] = str(allocator_cache_mib)
    # Read only by install_pytorch_vmm_allocator in the child bootstrap.
    child_environment["DDO_VMM_SEGMENTED_AUTO"] = "1" if segmented_pool else "0"
    child_environment["DDO_VMM_GROWABLE_RESERVE_BYTES"] = str(growable_reserve_gib * 1024**3)
    child_environment[LOCAL_BUDGET_CEILING_ENVIRONMENT] = local_budget_ceiling
    if root is not None:
        source_root = str(root / "src")
        existing_path = child_environment.get("PYTHONPATH")
        child_environment["PYTHONPATH"] = source_root if not existing_path else source_root + os.pathsep + existing_path
    result = subprocess.run(
        [sys.executable, "-c", _BOOTSTRAP, str(target), *arguments[1:]],
        env=child_environment,
        check=False,
    )
    raise SystemExit(result.returncode)
