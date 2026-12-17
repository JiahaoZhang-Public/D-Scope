from __future__ import annotations

import json
import sys
from types import SimpleNamespace

import pytest

from dscope.sae.checkpoint import load_checkpoint
from dscope.train.multi import BestCheckpointState, run_multi_training


def synthetic_multi_config(output_dir: str) -> dict[str, object]:
    return {
        "experiment": {"name": "synthetic_multi_sae"},
        "data": {"prompt_path": "synthetic", "seed": 0},
        "model": {"type": "synthetic", "checkpoint": "synthetic"},
        "inference": {"num_inference_steps": 1},
        "activation_pipeline": {
            "prompt_batch_size": 2,
            "buffer_tokens": 16,
            "storage_dtype": "preserve",
            "max_buffer_bytes": 2048,
            "shuffle": True,
            "seed": 0,
        },
        "sae_unit_defaults": {
            "activation": {"hook": "output"},
            "normalization": {"type": "none"},
            "sae": {
                "expansion_factor": 2,
                "top_k": 2,
                "auxk_coef": 0.03125,
                "examples_until_dead": 16,
                "decoder_unit_norm": True,
            },
            "training": {
                "steps": 2,
                "batch_size_tokens": 8,
                "lr": 1e-3,
                "seed": 0,
                "compute_dtype": "fp32",
                "optimizer_fused": False,
            },
            "checkpoint": {"every_steps": 1, "keep_optimizer": True},
        },
        "sae_units": [
            {"id": "layer_00_output", "activation": {"layer": 0}},
            {
                "id": "layer_01_update",
                "activation": {"layer": 1, "hook": "update"},
                "normalization": {"type": "mean_center", "center": "mean"},
            },
        ],
        "runtime": {
            "output_dir": output_dir,
            "device": "cpu",
            "synthetic": True,
            "synthetic_hidden_dim": 6,
            "synthetic_forward_batch": 2,
            "synthetic_tokens": 4,
        },
        "validation": {
            "enabled": True,
            "every_steps": 1,
            "token_count": 16,
            "batch_size_tokens": 8,
            "prompt_batch_size": 2,
            "buffer_tokens": 16,
            "storage_dtype": "preserve",
            "max_buffer_bytes": 2048,
        },
        "logging": {"local_every_steps": 1, "wandb_every_steps": 1},
        "wandb": {"enabled": False},
    }


def test_run_multi_training_writes_independent_unit_artifacts(tmp_path) -> None:
    run_dir = tmp_path / "run"
    summary = run_multi_training(synthetic_multi_config(str(run_dir)))

    assert summary["schema_version"] == "sae-shared-activation-training.v2"
    assert summary["unit_count"] == 2
    assert summary["activation_count"] == 2
    assert summary["normalization_calibration_tokens"] == 16
    assert summary["tokens_per_unit"] == 16
    assert summary["aggregate_layer_tokens"] == 32
    assert set(summary["hook_names"]) == {
        "layer_00:block_output",
        "layer_01:block_update",
    }

    for unit_id in ("layer_00_output", "layer_01_update"):
        unit_dir = run_dir / "units" / unit_id
        latest_checkpoint = unit_dir / "checkpoints" / "latest.pt"
        best_checkpoint = unit_dir / "checkpoints" / "best.pt"
        metrics = [json.loads(line) for line in (unit_dir / "metrics.jsonl").read_text().splitlines()]
        latest = load_checkpoint(latest_checkpoint)
        best = load_checkpoint(best_checkpoint)

        assert latest_checkpoint.is_file()
        assert best_checkpoint.is_file()
        assert (unit_dir / "normalizer_state.pt").is_file()
        assert len(metrics) == 2
        assert metrics[-1]["unit_id"] == unit_id
        assert latest.metadata["unit_id"] == unit_id
        assert latest.metadata["checkpoint_role"] == "latest"
        assert latest.metadata["activation_hook"] in {"block_output", "block_update"}
        assert len(latest.metadata["normalizer_state_sha256"]) == 64
        assert best.metadata["checkpoint_role"] == "best"
        assert best.optimizer_state is None
        assert summary["units"][unit_id]["final_validation_step"] == 2
        assert summary["units"][unit_id]["final_validation_mean_l0"] >= 0

    resolved = json.loads((run_dir / "final_summary.json").read_text())
    pipeline_rows = [json.loads(line) for line in (run_dir / "pipeline_metrics.jsonl").read_text().splitlines()]
    validation_rows = [json.loads(line) for line in (run_dir / "validation_metrics.jsonl").read_text().splitlines()]
    selection = json.loads((run_dir / "selection.json").read_text())
    assert resolved["unit_count"] == 2
    assert resolved["validation_events"] == 2
    assert len(pipeline_rows) == 2
    assert len(validation_rows) == 2
    assert (
        validation_rows[0]["pipeline"]["validation_prompt_ids_sha256"]
        == validation_rows[1]["pipeline"]["validation_prompt_ids_sha256"]
    )
    assert set(validation_rows[-1]["units"]) == {"layer_00_output", "layer_01_update"}
    assert set(selection["units"]) == {"layer_00_output", "layer_01_update"}
    assert pipeline_rows[-1]["aggregate_layer_tokens"] == 32
    assert (run_dir / "normalization_statistics.pt").is_file()
    normalizer_manifest = json.loads((run_dir / "normalization_statistics.json").read_text())
    assert normalizer_manifest["calibration_tokens"] == 16
    assert normalizer_manifest["scope"] == "shared"


def test_multi_training_deduplicates_shared_activation_requests(tmp_path) -> None:
    config = synthetic_multi_config(str(tmp_path / "run"))
    config["sae_units"] = [  # type: ignore[index]
        {"id": "raw", "activation": {"layer": 0}, "normalization": {"type": "none"}},
        {
            "id": "centered",
            "activation": {"layer": 0},
            "normalization": {"type": "mean_center", "center": "mean"},
        },
    ]

    summary = run_multi_training(config)

    assert summary["unit_count"] == 2
    assert summary["activation_count"] == 1
    assert len(summary["hook_names"]) == 1


def test_multi_training_shares_normalization_statistics_across_sae_families(tmp_path) -> None:
    config = synthetic_multi_config(str(tmp_path / "run"))
    config["sae_units"] = [  # type: ignore[index]
        {
            "id": "topk",
            "activation": {"layer": 0},
            "normalization": {"type": "mean_center", "center": "mean"},
        },
        {
            "id": "vanilla",
            "activation": {"layer": 0},
            "normalization": {"type": "mean_center", "center": "mean"},
            "sae": {"type": "vanilla_l1", "auxk_coef": 0.0, "sparsity_coefficient": 1e-3},
        },
        {
            "id": "jumprelu",
            "activation": {"layer": 0},
            "normalization": {"type": "mean_center", "center": "mean"},
            "sae": {
                "type": "jumprelu",
                "auxk_coef": 0.0,
                "sparsity_coefficient": 1e-3,
                "jumprelu_initial_l0": 2,
            },
        },
    ]

    summary = run_multi_training(config)

    assert summary["unit_count"] == 3
    assert summary["normalization_group_count"] == 1
    assert summary["jumprelu_threshold_group_count"] == 1
    group_ids = {summary["units"][unit_id]["normalization_group_id"] for unit_id in summary["unit_ids"]}
    assert len(group_ids) == 1


def test_multi_training_can_fit_one_normalizer_per_unit(tmp_path) -> None:
    config = synthetic_multi_config(str(tmp_path / "run"))
    config["activation_pipeline"]["normalization_scope"] = "per_unit"  # type: ignore[index]
    config["sae_units"] = [  # type: ignore[index]
        {
            "id": "vanilla_a",
            "activation": {"layer": 0},
            "normalization": {"type": "mean_center", "center": "mean"},
            "sae": {"type": "vanilla_l1", "auxk_coef": 0.0, "sparsity_coefficient": 1e-3},
        },
        {
            "id": "vanilla_b",
            "activation": {"layer": 0},
            "normalization": {"type": "mean_center", "center": "mean"},
            "sae": {"type": "vanilla_l1", "auxk_coef": 0.0, "sparsity_coefficient": 3e-3},
        },
    ]

    summary = run_multi_training(config)

    assert summary["normalization_scope"] == "per_unit"
    assert summary["normalization_group_count"] == 2
    group_ids = {summary["units"][unit_id]["normalization_group_id"] for unit_id in summary["unit_ids"]}
    assert len(group_ids) == 2
    assert all(len(summary["units"][unit_id]["normalizer_state_sha256"]) == 64 for unit_id in summary["unit_ids"])


def test_parallel_multi_training_requires_accelerator(tmp_path) -> None:
    config = synthetic_multi_config(str(tmp_path / "run"))
    config["activation_pipeline"]["unit_schedule"] = "parallel"  # type: ignore[index]

    with pytest.raises(ValueError, match="requires a CUDA"):
        run_multi_training(config)


def test_multi_training_checks_wandb_before_creating_the_run(monkeypatch, tmp_path) -> None:
    monkeypatch.setitem(sys.modules, "wandb", None)
    config = synthetic_multi_config(str(tmp_path / "run"))
    config["wandb"] = {"enabled": True, "mode": "offline"}  # type: ignore[index]

    with pytest.raises(ImportError, match=r"d-scope\[wandb\]"):
        run_multi_training(config)
    assert not (tmp_path / "run").exists()


def test_multi_training_namespaces_downsampled_wandb_metrics(monkeypatch, tmp_path) -> None:
    logs = []
    definitions = []
    init_kwargs = []

    class FakeRun:
        def define_metric(self, name, **kwargs):
            definitions.append((name, kwargs))

        def log(self, metrics, *, step=None):
            logs.append((step, dict(metrics)))

        def finish(self):
            self.finished = True

    run = FakeRun()
    monkeypatch.setitem(
        sys.modules,
        "wandb",
        SimpleNamespace(
            login=lambda **_kwargs: None,
            init=lambda **kwargs: init_kwargs.append(kwargs) or run,
        ),
    )
    config = synthetic_multi_config(str(tmp_path / "run"))
    config["wandb"] = {  # type: ignore[index]
        "enabled": True,
        "project": "d-scope",
        "group": "layerwise-training",
        "job_type": "shared-sae-training",
        "run_name": "synthetic",
        "tags": ["multi-sae", "synthetic"],
    }

    run_multi_training(config)

    assert init_kwargs[0]["group"] == "layerwise-training"
    assert init_kwargs[0]["job_type"] == "shared-sae-training"
    assert ("trainer/step", {}) in definitions
    assert [step for step, _ in logs] == [0, 1, 2]
    final_payload = logs[-1][1]
    assert "pipeline/aggregate_layer_tokens_per_second" in final_payload
    assert "units/layer_00_output/train/loss" in final_payload
    assert "units/layer_00_output/validation/mse" in final_payload
    assert "units/layer_00_output/selection/best_step" in final_payload
    assert run.finished is True


def test_multi_training_supports_shared_wandb_run_with_worker_prefix(monkeypatch, tmp_path) -> None:
    logs = []
    definitions = []
    init_kwargs = []
    settings_kwargs = []

    class FakeRun:
        id = "node-run"
        url = "https://example.invalid/node-run"

        def define_metric(self, name, **kwargs):
            definitions.append((name, kwargs))

        def log(self, metrics, *, step=None):
            logs.append((step, dict(metrics)))

        def finish(self):
            self.finished = True

    run = FakeRun()

    def settings(**kwargs):
        settings_kwargs.append(kwargs)
        return SimpleNamespace(**kwargs)

    monkeypatch.setitem(
        sys.modules,
        "wandb",
        SimpleNamespace(
            Settings=settings,
            login=lambda **_kwargs: None,
            init=lambda **kwargs: init_kwargs.append(kwargs) or run,
        ),
    )
    config = synthetic_multi_config(str(tmp_path / "run"))
    config["wandb"] = {  # type: ignore[index]
        "enabled": True,
        "project": "d-scope",
        "mode": "shared",
        "id": "node-run",
        "group": "parameter-tuning",
        "job_type": "parameter-tuning",
        "run_name": "node-00",
        "metric_prefix": "shards/shard-03",
        "settings": {
            "x_label": "worker-03",
            "x_primary": False,
            "x_update_finish_state": False,
            "x_stats_gpu_device_ids": [3],
        },
    }

    summary = run_multi_training(config)

    assert init_kwargs[0]["mode"] == "shared"
    assert init_kwargs[0]["id"] == "node-run"
    assert settings_kwargs == [config["wandb"]["settings"]]  # type: ignore[index]
    assert ("shards/shard-03/trainer/step", {}) in definitions
    assert "shards/shard-03/pipeline/aggregate_layer_tokens_per_second" in logs[-1][1]
    assert "shards/shard-03/units/layer_00_output/validation/mse" in logs[-1][1]
    assert [step for step, _ in logs] == [None, None, None]
    assert summary["wandb_run_id"] == "node-run"
    assert summary["wandb_metric_prefix"] == "shards/shard-03"


def test_best_checkpoint_minimizes_validation_mse_only() -> None:
    state = BestCheckpointState()

    assert state.consider(
        {"step": 1, "validation_mse": 0.1, "validation_explained_variance": 0.2, "validation_dead_feature_ratio": 0.5},
    )
    assert not state.consider(
        {"step": 2, "validation_mse": 0.2, "validation_explained_variance": 0.3, "validation_dead_feature_ratio": 0.0},
    )
    assert state.consider(
        {"step": 3, "validation_mse": 0.05, "validation_explained_variance": 0.4, "validation_dead_feature_ratio": 0.9},
    )
    assert state.step == 3
