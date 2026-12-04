"""A VMM profile's saved floor is the attach floor the floor build ran at, on every transport (CPU)."""
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from diffusers_dynamic_offloader import DynamicOffloadConfig
from diffusers_dynamic_offloader.profiles import (
    VMM_FLOOR_ARENA_HEADROOM_BYTES, _NamedProfile, load_dynamic_offload_profile, recommend_vmm_resident_budget,
)

MIB = 1024**2
GIB = 1024**3
# MiniMax-H3 on file-slice transport: two execution units plus headroom, no native execution buffer.
ATTACH_FLOOR = 994050048


def observation(**overrides):
    values = {"device_budget_bytes": int(7.6 * GIB), "peak_usage_bytes": 4 * GIB,
              "total_weight_resident_bytes": ATTACH_FLOOR, "execution_slots_bytes": 0, "page_bytes": 2 * MIB,
              "structural_floor_bytes": ATTACH_FLOOR}
    values.update(overrides)
    return values


def test_file_slice_floor_is_the_attach_floor_not_the_arena_headroom():
    result = recommend_vmm_resident_budget(observation(), 256 * MIB)
    assert result["floor_bytes"] == ATTACH_FLOOR
    # Before the observation carried the attach floor, a zero slot capacity saved the headroom alone.
    legacy = recommend_vmm_resident_budget(observation(structural_floor_bytes=None), 256 * MIB)
    assert legacy["floor_bytes"] == VMM_FLOOR_ARENA_HEADROOM_BYTES


def test_native_transport_floor_is_unchanged():
    slots = 603979776  # Qwen-Image / LTX image block_child slots, both page aligned.
    native = observation(execution_slots_bytes=slots, total_weight_resident_bytes=slots + 64 * MIB,
                         structural_floor_bytes=slots + 64 * MIB)
    assert recommend_vmm_resident_budget(native, 256 * MIB)["floor_bytes"] == slots + 64 * MIB
    del native["structural_floor_bytes"]  # Observations saved by schema 1.
    assert recommend_vmm_resident_budget(native, 256 * MIB)["floor_bytes"] == slots + 64 * MIB


def test_build_records_the_hook_attach_floor(tmp_path, monkeypatch):
    monkeypatch.setenv("DDO_PROFILE_DIR", str(tmp_path))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: None)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device=None: (3 * GIB, 8 * GIB))
    config = DynamicOffloadConfig(execution_mode="vmm_fast_runtime", execution_device="cuda",
                                  profile_name="file-slice", build_profile=True)
    module = torch.nn.Linear(2, 2)
    profile = _NamedProfile(module, config, component="transformer")
    profile.prepare()
    stats = {"fast_execution_buffer_capacity_bytes": 0, "fast_total_weight_resident_bytes": ATTACH_FLOOR,
             "fast_page_bytes": 2 * MIB, "fast_virtual_bytes": 40 * GIB}
    profile.attach_hook(SimpleNamespace(vmm_runtime_stats=lambda: stats, vmm_structural_floor_bytes=ATTACH_FLOOR))
    with profile.measure():
        for _ in range(3):
            module(torch.zeros(1, 2))
    record = load_dynamic_offload_profile(profile.context)
    assert record["observations"][-1]["vmm_residency"]["structural_floor_bytes"] == ATTACH_FLOOR
    assert record["recommendation"]["floor_budget_bytes"] == ATTACH_FLOOR
    assert record["recommendation"]["vmm_resident_weight_budget_bytes"] == ATTACH_FLOOR


@pytest.fixture
def before_native_attach(monkeypatch):
    import ddo_vmm_allocator.component_arena_adapter as adapter
    import diffusers_dynamic_offloader.profiles as profiles
    import diffusers_dynamic_offloader.vmm_model_arena as arena

    class BeforeNativeAttach(RuntimeError):
        pass

    def stop(*args):
        raise BeforeNativeAttach("CPU boundary before loading native allocator")

    monkeypatch.setattr(arena, "_load_native_allocator", stop)
    monkeypatch.setattr(adapter, "discover_component_layout", lambda *a, **k: None)
    monkeypatch.setattr(profiles, "vmm_component_structural_floor", lambda *a, **k: (
        864 * MIB, {"layout": "component", "floor_bytes": 864 * MIB}))
    return BeforeNativeAttach


def prepared_hook(before_native_attach, budget_gb, *, from_profile):
    from diffusers_dynamic_offloader.dynamic_offload import DynamicOffloadHook

    config = DynamicOffloadConfig(execution_mode="vmm_fast_runtime", execution_device="cuda",
                                  vmm_native_transport=True,
                                  vmm_resident_weight_budget_gb=budget_gb, vmm_staging_buffer_gb=4 / 1024)
    if from_profile:
        config = replace(config, _profile_budget_applied=True, _profile_floor_bytes=64 * MIB)
    hook = DynamicOffloadHook(config)
    with pytest.raises(before_native_attach):
        hook._prepare_vmm_fast_runtime(torch.nn.Linear(2, 2).eval())
    return hook


def test_a_saved_budget_below_the_attach_floor_runs_at_the_floor(before_native_attach):
    hook = prepared_hook(before_native_attach, 64 / 1024, from_profile=True)
    assert hook.vmm_structural_floor_bytes == 864 * MIB  # Two 400 MiB slots plus 64 MiB headroom.
    assert hook.vmm_resident_weight_budget_bytes == 864 * MIB
    correction = hook.state.planner_decisions["vmm_profile_floor_correction"]
    assert correction == {"saved_bytes": 64 * MIB, "applied_bytes": 864 * MIB,
                          "reason": "saved_budget_below_structural_floor"}


def test_a_saved_budget_above_the_floor_and_an_explicit_budget_stay_unchanged(before_native_attach):
    above = prepared_hook(before_native_attach, 3.0, from_profile=True)
    assert above.vmm_resident_weight_budget_bytes == 3 * GIB
    assert "vmm_profile_floor_correction" not in above.state.planner_decisions
    explicit = prepared_hook(before_native_attach, 64 / 1024, from_profile=False)
    assert explicit.vmm_resident_weight_budget_bytes == 64 * MIB  # An explicit budget stays authoritative.
    assert explicit.vmm_structural_floor_bytes is None
