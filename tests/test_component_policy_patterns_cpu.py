"""CPU contracts for component policy name patterns (opt-in, ComponentsManager-style names)."""

import pytest
import torch
from torch import nn

from diffusers_dynamic_offloader import DynamicOffloadSettings, enable_offload
from diffusers_dynamic_offloader.dynamic_offload import _component_preset_value, component_policy_family


def settings(preset, *, patterns, policies=None, environ=None):
    return DynamicOffloadSettings.from_env(
        execution_device="cpu", default_preset=preset, environ=environ or {}, running_on_wsl=False,
        component_policies=policies, component_policy_patterns=patterns,
    )


@pytest.mark.parametrize("name,family", [
    ("text_encoder", "text_encoder"), ("text_encoder_2", "text_encoder"), ("text_encoder_3", "text_encoder"),
    ("vae", "vae"), ("audio_vae", "vae"),
    ("unet", "transformer"), ("transformer", "transformer"), ("transformer_ref", "transformer"),
    ("connectors", "transformer"), ("controlnet", "transformer"),
])
def test_family_comes_from_the_declared_name(name, family):
    assert component_policy_family(name) == family


def test_default_keeps_exact_name_resolution():
    """Without the opt-in, names outside the preset keys keep today's behavior."""
    current = settings("one_shot_fast", patterns=False)
    assert _component_preset_value(current, "text_encoder", "GROUP_OFFLOAD", "0") == "1"
    assert _component_preset_value(current, "text_encoder_2", "GROUP_OFFLOAD", "0") == "0"
    assert _component_preset_value(current, "vae", "OFFLOAD_LOW_CPU_MEM_USAGE", "1") == "0"
    # The accepted LTX video audio VAE route keeps the caller's default.
    assert _component_preset_value(current, "audio_vae", "OFFLOAD_LOW_CPU_MEM_USAGE", "1") == "1"
    compat = settings("diffusers_leaf_offload_compat", patterns=False)
    assert _component_preset_value(compat, "unet", "GROUP_OFFLOAD", "0") == "0"


def test_patterns_apply_family_policies_to_new_names():
    linear = settings("one_shot_fast", patterns=True)
    assert _component_preset_value(linear, "text_encoder_2", "GROUP_OFFLOAD", "0") == "1"
    assert _component_preset_value(linear, "text_encoder_2", "OFFLOAD_TYPE", "") == "leaf_level"
    assert _component_preset_value(linear, "audio_vae", "ROUTE", "auto") == "diffusers_group_offload"
    compat = settings("diffusers_leaf_offload_compat", patterns=True)
    for name in ("unet", "transformer_ref", "transformer"):
        assert _component_preset_value(compat, name, "GROUP_OFFLOAD", "0") == "1"
        assert _component_preset_value(compat, name, "OFFLOAD_TYPE", "") == "leaf_level"


def test_exact_names_and_explicit_policies_stay_first():
    environ = {"DDO_TEXT_ENCODER_2_OFFLOAD_STREAM": "0"}
    explicit = settings("one_shot_fast", patterns=True, environ=environ,
                        policies={"text_encoder_2": {"GROUP_OFFLOAD": "0"}})
    # Explicit policies win over the preset family; the exact-name variable wins over it too.
    assert _component_preset_value(explicit, "text_encoder_2", "GROUP_OFFLOAD", "1") == "0"
    assert _component_preset_value(explicit, "text_encoder_2", "OFFLOAD_STREAM", "1", environ) == "0"
    assert _component_preset_value(explicit, "text_encoder_2", "OFFLOAD_STREAM", "0", {}) == "1"


def test_environment_enables_patterns():
    assert settings("one_shot_fast", patterns=None, environ={"DDO_COMPONENT_POLICY_PATTERNS": "1"}).component_policy_patterns
    assert not settings("one_shot_fast", patterns=None).component_policy_patterns


@pytest.mark.parametrize("patterns,route", [(False, "none"), (True, "diffusers_group_offload")])
def test_compat_preset_route_for_a_unet_named_component(patterns, route):
    """The SDXL check run: compat leaf fell back to resident for `unet` without patterns."""
    module = nn.Sequential(nn.Linear(4, 4)).eval()
    result = enable_offload(module, settings=settings("diffusers_leaf_offload_compat", patterns=patterns),
                            component="unet", execution_device="cpu", use_environment=False,
                            use_stream=False, record_stream=False)  # CPU has no streams; the route is checked.
    assert result.route == route
    report = result.metrics_snapshot().as_dict()["configuration"]["dynamic_offload_component_policy"]
    assert report["component"] == "unet" and report["pattern_matching"] is patterns
    assert report["policy_family"] == ("transformer" if patterns else None)
    assert report["policy_prefixes"] == (["UNET", "TRANSFORMER"] if patterns else ["UNET"])
    with torch.inference_mode():
        module(torch.randn(1, 4))
