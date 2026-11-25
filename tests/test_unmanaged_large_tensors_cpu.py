"""CPU contracts for large tensors of modules the linear runtime does not manage.

Execution and offload devices are both CPU here, so placement is observed by
instrumenting the move instead of comparing devices. These tests do not
establish CUDA behavior or performance.
"""

import pytest
import torch
from torch import nn

from diffusers_dynamic_offloader import enable_offload
from diffusers_dynamic_offloader.dynamic_offload import DynamicOffloadConfig, DynamicOffloadHook

THRESHOLD = 1024 * 1024


class ConvBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(64, 64)
        self.norm = nn.GroupNorm(4, 64)
        self.conv = nn.Conv2d(64, 640, 3, padding=1)  # 1.41 MiB float32 weight

    def forward(self, x):
        return self.conv(self.norm(x)).mean() + self.proj(x.mean((2, 3))).mean()


def config(**kwargs):
    return DynamicOffloadConfig(
        execution_mode="linear_runtime", execution_device="cpu", offload_device="cpu",
        small_tensor_threshold_bytes=THRESHOLD, pin_cpu_memory=False, **kwargs,
    )


def attach(model, **kwargs):
    result = enable_offload(model, component="unet", config=config(**kwargs), route="dynamic_offload",
                            execution_device="cpu", use_environment=False)
    return result.hook.state.planner_decisions


@pytest.fixture
def moved(monkeypatch):
    """Record the large tensors handed to the opt-in placement."""
    recorded = []
    original = DynamicOffloadHook._place_unmanaged_large_tensors

    def spy(self, tensors):
        recorded.extend(tuple(tensor.shape) for tensor in tensors)
        return original(self, tensors)

    monkeypatch.setattr(DynamicOffloadHook, "_place_unmanaged_large_tensors", spy)
    return recorded


def test_default_reports_large_unmanaged_tensor_without_moving_it(moved):
    model = ConvBlock().eval()
    decisions = attach(model)
    assert moved == [(640, 64, 3, 3)]
    assert decisions["unmanaged_large_tensor_count"] == 1
    assert decisions["unmanaged_large_tensor_gb"] == round(640 * 64 * 9 * 4 / 1024**3, 4)
    assert decisions["unmanaged_large_tensor_placement"] == "offload_device"
    assert "forward" not in vars(model.conv)


def test_opt_in_places_large_unmanaged_tensor_and_records_setup():
    model = ConvBlock().eval()
    result = enable_offload(model, component="unet", config=config(resident_unmanaged_parameters=True),
                            route="dynamic_offload", execution_device="cpu", use_environment=False)
    state = result.hook.state
    assert state.planner_decisions["unmanaged_large_tensor_placement"] == "execution_device"
    assert state.setup_bytes_by_action["unmanaged_large_tensors_to_device"] == 640 * 64 * 9 * 4
    with torch.inference_mode():
        assert torch.isfinite(model(torch.randn(1, 64, 4, 4)))


def test_linear_only_components_report_no_unmanaged_tensors(moved):
    model = nn.Sequential(nn.Linear(512, 1024), nn.LayerNorm(1024), nn.Linear(1024, 512)).eval()
    decisions = attach(model)
    assert moved == []
    assert decisions["unmanaged_large_tensor_count"] == 0
    assert decisions["unmanaged_large_tensor_placement"] == "none"


def test_convolution_offload_manages_convolutions_instead(moved):
    model = ConvBlock().eval()
    decisions = attach(model, linear_convolution_offload=True)
    assert moved == []
    assert decisions["unmanaged_large_tensor_count"] == 0
    assert "forward" in vars(model.conv)


def test_opt_in_is_validated():
    with pytest.raises(ValueError, match="boolean"):
        DynamicOffloadConfig(resident_unmanaged_parameters=1)
    with pytest.raises(ValueError, match="linear_runtime"):
        DynamicOffloadConfig(resident_unmanaged_parameters=True)
    assert DynamicOffloadConfig().resident_unmanaged_parameters is False
