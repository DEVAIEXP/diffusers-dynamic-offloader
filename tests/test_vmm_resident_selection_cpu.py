"""Profile persistence and hierarchy-sensitive auxiliary selection, CPU only."""

from types import SimpleNamespace

import pytest
import torch

from diffusers_dynamic_offloader import DynamicOffloadConfig
from diffusers_dynamic_offloader.profiles import _NamedProfile, vmm_component_structural_floor
from ddo_vmm_allocator.component_arena_adapter import discover_component_layout


class Sources:
    def lookup(self, source):
        return ("immutable", source.data_ptr())


def test_profile_floor_accounts_for_selected_native_lifetime_backing():
    root = torch.nn.Sequential(torch.nn.Linear(32, 32), torch.nn.LayerNorm(32)).eval()
    floor, geometry = vmm_component_structural_floor(root, Sources(), page_bytes=2 * 1024**2)
    selected = geometry["resident_selection"]
    assert selected["selected_groups"] == 3
    assert floor == 70 * 1024**2
    assert geometry["component_lifetime_payload_bytes"] == 1152
    assert discover_component_layout(root, Sources(), buffer_limit_bytes=1024**2,
                                     auto_resident_auxiliaries=True).resident_selection == selected


def session():
    config = DynamicOffloadConfig(execution_mode="vmm_fast_runtime", profile_name="cpu-selection")
    profile = _NamedProfile(None, config)
    profile.report["status"] = "applied"
    return profile


def test_profile_use_rejects_changed_selection_before_forward():
    p = session()
    p.report["vmm_residency"] = {"resident_selection": {"selection_sha256": "old"}}
    hook = SimpleNamespace(_vmm_fast_adapter=SimpleNamespace(
        component_report={"resident_selection": {"selection_sha256": "new"}}))
    with pytest.raises(ValueError, match="differs from the saved profile"):
        p.attach_hook(hook)
    assert p.report["resident_selection_check"] == "mismatch"


def test_profile_use_accepts_identical_selection():
    p = session()
    selected = {"selection_sha256": "same", "selected_groups": 3}
    p.report["vmm_residency"] = {"resident_selection": selected}
    p.attach_hook(SimpleNamespace(_vmm_fast_adapter=SimpleNamespace(component_report={
        "resident_selection": selected.copy()})))
    assert p.report["resident_selection_check"] == "match"


def test_two_builds_refuse_changed_selection():
    p = session()
    p._vmm_build_stage = "ceiling"
    p._vmm_pending = {"resident_selection": {"selection_sha256": "old"}}
    with pytest.raises(ValueError, match="changed between profile builds"):
        p._vmm_build_recommendation({"resident_selection": {"selection_sha256": "new"}})


def test_missing_profile_does_not_refuse_automatic_selection():
    p = session()
    p.report["status"] = "missing"
    p.attach_hook(SimpleNamespace(_vmm_fast_adapter=SimpleNamespace(component_report={
        "resident_selection": {"selection_sha256": "new"}})))
    assert "resident_selection_check" not in p.report
