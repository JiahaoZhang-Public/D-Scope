"""R(t) calibration batches, run-config environments and the shipped paper configs of the benchmark."""

from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml

from dscope.bench import calibrate as calibrate_module
from dscope.bench.calibrate import calibrate_benchmark_residual_rms
from dscope.bench.data import BENCHMARK_SHA256, SPLITS_SHA256
from dscope.bench.environments import resolve_run_environment
from dscope.bench.evaluate import EvalConfig
from dscope.models.environment import ModelEnvironment, load_yaml_mapping, resolve_environment
from dscope.steering.calibration import CalibrationBatch

ROOT = Path(__file__).resolve().parents[3]
CONFIGS = ROOT / "configs" / "paper"
STEERING = CONFIGS / "steering_benchmark"
SHA256 = re.compile(r"^[0-9a-f]{64}$")


def test_calibration_batches_are_fixed_shape_with_padding_excluded(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, kit: SimpleNamespace
) -> None:
    captured: dict[str, Any] = {}
    adapter = object()

    def fake_calibrate(loaded: object, environment: Any, batches: Any, **kwargs: Any) -> dict[str, Any]:
        captured.update(kwargs, adapter=loaded, environment=environment, batches=list(batches))
        return {"residual_rms_l2_by_step": [1.0]}

    monkeypatch.setattr(calibrate_module, "load_adapter", lambda _environment: adapter)
    monkeypatch.setattr(calibrate_module, "calibrate_residual_rms", fake_calibrate)
    environment = ModelEnvironment(
        environment_id="toy",
        family="sana",
        adapter_name="toy",
        model_config={},
        inference={"num_inference_steps": 1, "guidance_scale": 0.0},
        fixed_batch_size=2,
        token_grid=(2, 2),
    )
    cases = [kit.case(f"color-001-ctx0{index}") for index in (1, 2, 3)]

    result = calibrate_benchmark_residual_rms(
        environment,
        cases,
        seeds=[0],
        layer=14,
        hook_mode="block_output",
        family="sana",
        output_path=tmp_path / "r.json",
    )

    assert result == {"residual_rms_l2_by_step": [1.0]}
    assert captured["adapter"] is adapter and captured["environment"] is environment
    assert captured["batches"] == [
        CalibrationBatch(prompts=[cases[0].source_prompt, cases[1].source_prompt], seeds=[0, 0], real_count=2),
        CalibrationBatch(prompts=[cases[2].source_prompt, cases[2].source_prompt], seeds=[0, 0], real_count=1),
    ]
    assert (captured["family"], captured["layer"], captured["hook_mode"]) == ("sana", 14, "block_output")
    assert captured["case_count"] == 3 and captured["seeds"] == [0]


def test_paper_run_config_resolves_its_three_environments() -> None:
    run = load_yaml_mapping(STEERING / "run.yaml")
    resolved = {
        raw["id"]: resolve_environment(run, raw["id"], device="cpu", cache_dir=None, local_files_only=True)
        for raw in run["model_environments"]
    }
    assert {key: (env.uses_cfg, env.token_count, env.fixed_batch_size) for key, env in resolved.items()} == {
        "sana_student_default": (False, 1024, 16),
        "sana_teacher_default": (True, 1024, 16),
        "nitro_student_default": (False, 4096, 12),
    }
    assert resolved["nitro_student_default"].inference["timesteps"] == [400]
    assert run["methods"]["sae"]["strengths"] == run["methods"]["dense"]["strengths"]
    assert run["methods"]["sae"]["strengths"] == [0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0, 1.5]
    assert run["retrieval"]["strategies"] == ["direct", "contrastive"]
    assert (run["benchmark"]["sha256"], run["benchmark"]["splits_sha256"]) == (BENCHMARK_SHA256, SPLITS_SHA256)
    assert run["working_image_io"] == {"format": "png", "lossless": True, "png_compress_level": 0, "writer_threads": 4}


def test_units_file_pins_thirty_released_checkpoints_and_indexes() -> None:
    units = load_yaml_mapping(STEERING / "units.yaml")
    run = load_yaml_mapping(STEERING / "run.yaml")
    assert len(units["units"]) == 30
    assert len({unit["unit_id"] for unit in units["units"]}) == 30
    for unit in units["units"]:
        assert SHA256.match(unit["checkpoint_sha256"]) and SHA256.match(unit["feature_index_sha256"])
        prefix = "sana_sprint_0.6b__layer_14__" if unit["family"] == "sana" else "nitro_1_pixart_0.6b__layer_14__"
        assert unit["unit_id"].startswith(prefix)
    for family, catalog in run["retrieval"]["catalogs"].items():
        entry = units["families"][family]
        assert (entry["feature_catalog_repository"], entry["feature_catalog_revision"]) == (
            catalog["repo"],
            catalog["revision"],
        )
        assert entry["checkpoint_path"] == "units/{unit_id}/best.pt"
        assert entry["feature_index_path"] == "units/{unit_id}/manifest.json"
    assert "hf://buckets" not in (STEERING / "units.yaml").read_text(encoding="utf-8")


def test_catalog_and_protocol_share_the_one_step_environments() -> None:
    catalog = load_yaml_mapping(CONFIGS / "visual_index" / "catalog.yaml")
    protocol = load_yaml_mapping(STEERING / "protocol.yaml")
    assert catalog["model_environments"] == protocol["model_environments"]
    assert catalog["experiment"] == {"layer": 14, "hook_mode": "block_output"}
    assert catalog["encoder"]["revision"] == protocol["retrieval"]["encoder"]["revision"]
    assert "strategies" not in protocol["retrieval"]
    assert catalog["catalog"]["image_count"] == 10_000


def test_teaser_run_config_overrides_the_protocol_environments() -> None:
    protocol = load_yaml_mapping(STEERING / "protocol.yaml")
    run = load_yaml_mapping(CONFIGS / "teaser" / "run.yaml")
    sana = resolve_run_environment(
        protocol, run, "sana", device="cpu", cache_dir=None, local_files_only=True, load_vae=False
    )
    nitro = resolve_run_environment(
        protocol, run, "nitro", device="cpu", cache_dir=None, local_files_only=True, load_vae=True
    )
    assert sana.environment_id == "run1_sana"
    assert sana.inference == {"num_inference_steps": 2, "guidance_scale": 4.5}
    assert sana.fixed_batch_size == 18 and sana.model_config["load_vae"] is False
    assert nitro.inference == {
        "num_inference_steps": 1,
        "guidance_scale": 0.0,
        "timesteps": [400],
        "clean_caption": False,
    }
    assert nitro.fixed_batch_size == 10 and nitro.model_config["load_vae"] is True
    assert run["run"]["seeds"] == [42] and run["intervention"]["rho"] == 0.1


def test_evaluation_constants_and_aliases() -> None:
    config = yaml.safe_load((STEERING / "evaluation.yaml").read_text(encoding="utf-8"))
    assert EvalConfig.from_dict(config) == EvalConfig()
    aliases = yaml.safe_load((STEERING / "segmentation_aliases.yaml").read_text(encoding="utf-8"))["aliases"]
    assert aliases["parasol"] == ["beach umbrella"] and len(aliases) == 20


def test_paper_configs_carry_no_internal_experiment_ids() -> None:
    for path in [*CONFIGS.joinpath("steering_benchmark").glob("*.yaml"), *CONFIGS.joinpath("teaser").glob("*.yaml")]:
        text = path.read_text(encoding="utf-8")
        assert not re.search(r"\bE30\d\b", text), path
    assert not re.search(r"\bE30\d\b", (CONFIGS / "visual_index" / "catalog.yaml").read_text(encoding="utf-8"))
