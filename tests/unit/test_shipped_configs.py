"""The default configs under ``configs/`` load with the ported loaders."""

from __future__ import annotations

from pathlib import Path

import pytest

from dscope.config import load_config
from dscope.hooks import load_hook_specs
from dscope.models import get_visual_adapter

CONFIGS = Path(__file__).resolve().parents[2] / "configs"


@pytest.mark.parametrize("path", sorted((CONFIGS / "hooks").glob("*.yaml")), ids=lambda path: path.stem)
def test_hook_configs_resolve_a_layer_template(path: Path) -> None:
    spec = load_hook_specs(path, layer=14)[0]

    assert spec.module_path == "transformer_blocks.14"
    assert spec.name in {"block_14_resid_post", "block_14_update"}


@pytest.mark.parametrize("path", sorted((CONFIGS / "models").glob("*.yaml")), ids=lambda path: path.stem)
def test_model_configs_name_a_registered_visual_adapter(path: Path) -> None:
    config = load_config(path)

    assert get_visual_adapter(config["type"]).name == config["type"]
    assert config["resolution"] == 1024


def test_sae_default_config_matches_trainer_defaults() -> None:
    config = load_config(CONFIGS / "sae" / "topk_default.yaml")

    assert config["type"] == "topk"
    assert config["expansion_factor"] == 16
    assert config["top_k"] == 64


def test_activation_input_methods_cover_expected_variants() -> None:
    config = load_config(CONFIGS / "sae" / "activation_input_methods.yaml")
    methods = config["methods"]

    assert set(methods) == {
        "baseline_topk",
        "topk_auxk",
        "mean_center",
        "layernorm_sqrt_d",
        "mean_center_auxk",
    }
    assert methods["baseline_topk"]["normalization"]["type"] == "none"
    assert methods["baseline_topk"]["sae"]["auxk_coef"] == 0.0
    assert methods["topk_auxk"]["normalization"]["type"] == "none"
    assert methods["topk_auxk"]["sae"]["auxk_coef"] > 0
    assert methods["mean_center"]["normalization"]["type"] == "mean_center"
    assert methods["mean_center"]["normalization"]["center"] == "geometric_median"
    assert methods["layernorm_sqrt_d"]["normalization"]["type"] == ("layernorm_sqrt_d")
    assert methods["mean_center_auxk"]["normalization"]["type"] == "mean_center"
    assert methods["mean_center_auxk"]["normalization"]["center"] == "geometric_median"
    assert methods["mean_center_auxk"]["sae"]["auxk_coef"] > 0
