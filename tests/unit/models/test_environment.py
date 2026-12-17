"""Model environments (``dscope.models.environment``)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from dscope.models.environment import load_yaml_mapping, resolve_environment

SANA_REVISION = "aa76e7f4f4928f378716b6716a2130fba3caf5b1"


def _protocol() -> dict[str, Any]:
    return {
        "model_environments": [
            {
                "id": "sana_distilled_steps1",
                "family": "sana",
                "adapter": "sana_sprint",
                "checkpoint": "Efficient-Large-Model/Sana_Sprint_0.6B_1024px_diffusers",
                "revision": SANA_REVISION,
                "kind": "distilled",
                "inference_steps": 1,
                "guidance_scale": 0.0,
                "fixed_batch_size": 8,
                "token_grid": [32, 32],
            },
            {
                "id": "nitro_distilled_steps4",
                "family": "nitro",
                "adapter": "nitro_pixart",
                "checkpoint": "amd/Nitro-1-PixArt",
                "revision": "c10ef2c0f540640acf07d31d7492dc6aa5e68c09",
                "base_checkpoint": "PixArt-alpha/PixArt-Sigma-XL-2-1024-MS",
                "base_revision": "e102b3591cc82e97071b8b4cb90d834d0c487207",
                "kind": "distilled",
                "inference_steps": 4,
                "guidance_scale": 0.0,
                "timesteps": [400, 300, 200, 100],
                "fixed_batch_size": 8,
                "token_grid": [64, 64],
            },
            {
                "id": "sana_teacher_steps20",
                "family": "sana",
                "adapter": "sana_teacher",
                "checkpoint": "Efficient-Large-Model/SANA1.5_1.6B_1024px_diffusers",
                "revision": "b" * 40,
                "kind": "teacher",
                "inference_steps": 20,
                "guidance_scale": 4.5,
                "fixed_batch_size": 4,
                "token_grid": [32, 32],
            },
            {
                "id": "unresolved",
                "family": "sana",
                "adapter": "sana_sprint",
                "checkpoint": "x",
                "revision": "c" * 40,
                "inference_steps": 1,
                "guidance_scale": 0.0,
                "timesteps": "required",
                "fixed_batch_size": 1,
                "token_grid": [2, 2],
            },
        ]
    }


def _resolve(environment_id: str) -> Any:
    return resolve_environment(_protocol(), environment_id, device="cpu", cache_dir=None, local_files_only=True)


def test_nitro_four_step_extrapolation_uses_registered_schedule() -> None:
    environment = _resolve("nitro_distilled_steps4")

    assert environment.inference["timesteps"] == [400, 300, 200, 100]
    assert environment.model_config["base_checkpoint"] == "PixArt-alpha/PixArt-Sigma-XL-2-1024-MS"
    assert environment.token_count == 4096


def test_sana_sprint_uses_embedded_guidance_without_cfg_batch_expansion() -> None:
    environment = _resolve("sana_distilled_steps1")
    environment.inference["guidance_scale"] = 4.5

    assert environment.uses_cfg is False
    assert environment.model_config == {
        "type": "sana_sprint",
        "checkpoint": "Efficient-Large-Model/Sana_Sprint_0.6B_1024px_diffusers",
        "revision": SANA_REVISION,
        "dtype": "bf16",
        "resolution": 1024,
        "device": "cpu",
        "cache_dir": None,
        "local_files_only": True,
        "progress_bar": False,
    }


def test_teacher_guidance_uses_cfg_batch_expansion() -> None:
    assert _resolve("sana_teacher_steps20").uses_cfg is True


def test_environment_resolution_rejects_unknown_and_unresolved_entries() -> None:
    with pytest.raises(ValueError, match="exactly one"):
        _resolve("missing")
    with pytest.raises(ValueError, match="unresolved timesteps"):
        _resolve("unresolved")


def test_load_yaml_mapping_requires_a_mapping(tmp_path: Path) -> None:
    path = tmp_path / "list.yaml"
    path.write_text("- 1\n", encoding="utf-8")
    with pytest.raises(TypeError, match="YAML mapping"):
        load_yaml_mapping(path)
