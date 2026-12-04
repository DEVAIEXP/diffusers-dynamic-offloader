"""CPU/meta-only setup accounting; no CUDA initialization or device queries."""

import pytest
import torch

from diffusers_dynamic_offloader import dynamic_offload as ddo


def make_hook(mode="vmm_fast_runtime"):
    return ddo.DynamicOffloadHook(ddo.DynamicOffloadConfig(
        execution_mode=mode, execution_device="meta", offload_device="cpu",
        small_tensor_threshold_bytes=16, verbose=False,
    ))










@pytest.mark.parametrize("mode,prepare_method", [
    ("vmm_fast_runtime", "_prepare_vmm_fast_runtime"),
    ("vmm_runtime", "_prepare_vmm_runtime"),
    ("linear_runtime", "_prepare_linear_runtime"),
])
def test_metadata_accounting_is_exclusive_to_fast_route(monkeypatch, mode, prepare_method):
    hook = make_hook(mode)
    model = torch.nn.Linear(3, 4)
    state = ddo.DynamicOffloadState()
    monkeypatch.setattr(ddo, "build_dynamic_offload_plan", lambda *args: state)
    monkeypatch.setattr(hook, prepare_method, lambda model: None)
    hook.initialize_hook(model)
    assert ("vmm_fast_plan_metadata" in state.setup_seconds_by_action) == (mode == "vmm_fast_runtime")
