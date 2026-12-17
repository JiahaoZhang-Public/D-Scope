from __future__ import annotations

import copy
import json
import sys

import pytest
import torch

from dscope.sae.checkpoint import load_checkpoint
from dscope.train.single import (
    build_trainer_config,
    build_validation_settings,
    run_training,
)


def synthetic_config(output_dir: str) -> dict[str, object]:
    return {
        "experiment": {"name": "synthetic_topk"},
        "data": {"prompt_path": "synthetic"},
        "model": {"type": "synthetic", "checkpoint": "synthetic"},
        "inference": {"num_inference_steps": 1},
        "activation": {
            "source": "synthetic",
            "hook_name": "synthetic",
            "layer": 0,
            "hidden_dim": 6,
        },
        "stream": {
            "batch_size_tokens": 8,
            "buffer_tokens": 16,
            "shuffle": True,
            "seed": 0,
        },
        "normalization": {"type": "mean_scalar_norm"},
        "sae": {
            "expansion_factor": 2,
            "top_k": 2,
            "auxk_coef": 0.03125,
            "examples_until_dead": 16,
            "decoder_unit_norm": True,
        },
        "train": {
            "steps": 2,
            "lr": 1e-3,
            "lr_sweep": [1e-3, 3e-4],
            "seed": 0,
        },
        "validation": {"batches": 1, "every_steps": 1},
        "checkpoint": {"keep_optimizer": True, "every_steps": 1},
        "runtime": {
            "output_dir": output_dir,
            "device": "cpu",
            "synthetic": True,
            "synthetic_hidden_dim": 6,
            "synthetic_forward_batch": 2,
            "synthetic_tokens": 4,
        },
        "wandb": {"enabled": False},
    }


def test_run_training_writes_checkpoint_and_metrics(tmp_path) -> None:
    config = synthetic_config(str(tmp_path / "run"))

    final_metrics = run_training(config)

    checkpoint_path = tmp_path / "run" / "checkpoints" / "sae_checkpoint.pt"
    metrics_path = tmp_path / "run" / "final_metrics.json"
    input_statistics_path = tmp_path / "run" / "input_statistics.json"
    loaded = load_checkpoint(checkpoint_path)
    saved_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    input_statistics = json.loads(input_statistics_path.read_text(encoding="utf-8"))

    assert checkpoint_path.exists()
    assert input_statistics_path.exists()
    assert final_metrics["tokens_seen"] == 16
    assert final_metrics["outlier_severity_gamma"] is not None
    assert input_statistics["outlier_severity_gamma"] is not None
    assert saved_metrics["tokens_seen"] == 16
    assert loaded.metadata["unit_id"] == "synthetic_topk"
    assert loaded.metadata["activation_source"] == "synthetic"
    assert loaded.metadata["outlier_severity_gamma"] is not None
    report = (tmp_path / "run" / "report.md").read_text(encoding="utf-8")
    assert "dscope evaluate checkpoint" in report
    assert "learning rate" not in report and "patching" not in report


def test_single_sae_seed_controls_initialization(tmp_path) -> None:
    def train_once(name: str, seed: int) -> torch.Tensor:
        config = synthetic_config(str(tmp_path / name))
        config["train"] = {"steps": 2, "seed": seed}
        run_training(config)
        return load_checkpoint(tmp_path / name / "checkpoints/sae_checkpoint.pt").sae.decoder_directions()

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(96)
        first = train_once("first", 0)
        torch.manual_seed(17)
        assert torch.equal(first, train_once("repeat", 0))
        assert not torch.equal(first, train_once("other", 1))


def test_run_training_checks_wandb_before_creating_the_run(monkeypatch, tmp_path) -> None:
    monkeypatch.setitem(sys.modules, "wandb", None)
    config = synthetic_config(str(tmp_path / "run"))
    config["wandb"] = {"enabled": True, "mode": "offline"}

    with pytest.raises(ImportError, match=r"d-scope\[wandb\]"):
        run_training(config)
    assert not (tmp_path / "run").exists()


def test_build_trainer_config_defaults_to_expansion_factor_16() -> None:
    config = synthetic_config("unused")
    del config["sae"]["expansion_factor"]  # type: ignore[index]

    trainer_config = build_trainer_config(config)

    assert trainer_config.expansion_factor == 16


def test_build_trainer_config_reads_input_transform_options() -> None:
    config = synthetic_config("unused")
    config["normalization"] = {
        "type": "mean_center",
        "center": "geometric_median",
        "geometric_median_max_iter": 4,
        "geometric_median_tol": 1e-4,
    }

    trainer_config = build_trainer_config(config)

    assert trainer_config.normalization_type == "mean_center"
    assert trainer_config.normalization_center == "geometric_median"
    assert trainer_config.geometric_median_max_iter == 4
    assert trainer_config.geometric_median_tol == 1e-4


def test_build_trainer_config_reads_efficiency_options() -> None:
    config = synthetic_config("unused")
    config["train"]["compute_dtype"] = "bf16"  # type: ignore[index]
    config["train"]["optimizer_fused"] = True  # type: ignore[index]

    trainer_config = build_trainer_config(config)

    assert trainer_config.compute_dtype == "bf16"
    assert trainer_config.optimizer_fused is True


def test_build_validation_settings_counts_prompt_tokens() -> None:
    config = synthetic_config("unused")
    config["validation"] = {
        "every_steps": 5000,
        "prompt_count": 1024,
        "tokens_per_prompt": 1024,
        "batch_size_tokens": 4096,
        "prompt_batch_size": 4,
        "ms": {
            "enabled": True,
            "max_tokens": 1_048_576,
            "max_features": 256,
            "top_units": 128,
        },
    }

    settings = build_validation_settings(config)

    assert settings["every_steps"] == 5000
    assert settings["prompt_count"] == 1024
    assert settings["token_count"] == 1_048_576
    assert settings["batches"] == 256
    assert settings["prompt_batch_size"] == 4
    assert settings["ms_config"] is not None
    assert settings["ms_config"].max_tokens == 1_048_576
    assert settings["ms_config"].max_features == 256
    assert settings["ms_config"].top_units == 128


def test_build_validation_settings_rejects_external_openclip_ms() -> None:
    config = synthetic_config("unused")
    for disabled in (None, False, {"enabled": False, "every_steps": 10_000}):
        config["validation"] = {"every_steps": 10_000, "external_openclip_ms": disabled}
        assert "external_openclip_ms" not in build_validation_settings(config)

    config["validation"] = {"external_openclip_ms": {"enabled": True, "every_steps": 10_000}}
    with pytest.raises(ValueError, match="external_openclip_ms is not supported"):
        build_validation_settings(config)

    config["validation"] = {"external_openclip_ms": "yes"}
    with pytest.raises(TypeError, match="must be a mapping"):
        build_validation_settings(config)


def test_run_training_with_baseline_transform_and_no_auxk(tmp_path) -> None:
    config = synthetic_config(str(tmp_path / "run"))
    config["normalization"] = {"type": "none"}
    config["sae"]["auxk_coef"] = 0.0  # type: ignore[index]
    config["sae"]["examples_until_dead"] = 1  # type: ignore[index]
    config["train"]["steps"] = 3  # type: ignore[index]

    final_metrics = run_training(config)
    checkpoint_path = tmp_path / "run" / "checkpoints" / "sae_checkpoint.pt"
    loaded = load_checkpoint(checkpoint_path)

    assert final_metrics["input_transform"] == "none"
    assert final_metrics["auxk_enabled"] is False
    assert final_metrics["auxk_loss"] == 0.0
    assert "activation_bias_norm" in final_metrics
    assert loaded.metadata["input_transform"] == "none"
    assert loaded.metadata["auxk_enabled"] is False


def test_run_training_reports_validation_ms_when_enabled(tmp_path) -> None:
    config = synthetic_config(str(tmp_path / "run"))
    config["validation"]["ms"] = {  # type: ignore[index]
        "enabled": True,
        "max_tokens": 8,
        "max_features": 4,
        "top_units": 2,
        "min_units": 2,
    }

    final_metrics = run_training(config)

    assert "validation_ms" in final_metrics
    assert final_metrics["validation_ms_feature_count"] >= 0
    assert final_metrics["validation_ms_token_count"] >= 0


def test_run_training_respects_validation_interval(tmp_path) -> None:
    config = synthetic_config(str(tmp_path / "run"))
    config["train"]["steps"] = 3  # type: ignore[index]
    config["validation"]["every_steps"] = 2  # type: ignore[index]

    run_training(config)

    rows = [json.loads(line) for line in (tmp_path / "run" / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]

    assert "validation_mse" not in rows[0]
    assert "validation_mse" in rows[1]
    assert "validation_mse" in rows[2]


def test_run_training_rejects_external_openclip_ms_before_writing_outputs(tmp_path) -> None:
    config = synthetic_config(str(tmp_path / "run"))
    config["validation"]["external_openclip_ms"] = {  # type: ignore[index]
        "enabled": True,
        "every_steps": 1,
        "save_images": False,
    }

    with pytest.raises(ValueError, match="external_openclip_ms is not supported"):
        run_training(config)

    assert not (tmp_path / "run").exists()


def test_run_training_resumes_from_checkpoint_to_target_steps(tmp_path) -> None:
    config = synthetic_config(str(tmp_path / "run"))
    run_training(config)

    checkpoint_path = tmp_path / "run" / "checkpoints" / "sae_checkpoint.pt"
    resumed = copy.deepcopy(config)
    resumed["train"]["steps"] = 4  # type: ignore[index]
    resumed["checkpoint"]["resume_from"] = str(checkpoint_path)  # type: ignore[index]

    final_metrics = run_training(resumed)

    metrics_path = tmp_path / "run" / "metrics.jsonl"
    rows = [json.loads(line) for line in metrics_path.read_text(encoding="utf-8").splitlines()]
    loaded = load_checkpoint(checkpoint_path)

    assert len(rows) == 4
    assert final_metrics["step"] == 4
    assert final_metrics["tokens_seen"] == 32
    assert loaded.trainer_state["steps_completed"] == 4
    assert loaded.trainer_state["tokens_seen"] == 32
    assert loaded.optimizer_state is not None
