"""Execution unit level configuration contracts without CUDA initialization."""

import pytest

from diffusers_dynamic_offloader import dynamic_offload as runtime


def test_default_execution_unit_level_is_block_child():
    assert runtime.DynamicOffloadConfig().vmm_execution_unit_level == "block_child"
    settings = runtime.load_dynamic_offload_settings_from_env(
        environ={"DDO_EXECUTION_MODE": "vmm_fast_runtime"}, running_on_wsl=False)
    assert settings.config.vmm_execution_unit_level == "block_child"
    assert settings.as_metrics()["dynamic_offload_vmm_execution_unit_level"] == "block_child"


@pytest.mark.parametrize("value, expected", [("block", "block"), (" Block_Child ", "block_child")])
def test_environment_selects_execution_unit_level(value, expected):
    settings = runtime.load_dynamic_offload_settings_from_env(
        environ={"DDO_EXECUTION_MODE": "vmm_fast_runtime", "DDO_VMM_EXECUTION_UNIT_LEVEL": value},
        running_on_wsl=False)
    assert settings.config.vmm_execution_unit_level == expected


def test_supported_levels_match_the_allocator_adapter():
    from ddo_vmm_allocator.component_arena_adapter import discover_component_layout
    from types import SimpleNamespace
    import torch

    root = torch.nn.ModuleList([torch.nn.Linear(2, 2)]).eval()
    for level in runtime.VMM_EXECUTION_UNIT_LEVELS:
        layout = discover_component_layout(root, SimpleNamespace(lookup=lambda source: ("metadata-only", 0)),
                                          buffer_limit_bytes=1024, unit_level=level)
        assert layout.units
