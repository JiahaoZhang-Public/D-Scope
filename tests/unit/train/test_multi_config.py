from __future__ import annotations

import pytest

from dscope.train import resolve_multi_sae_plan


def config() -> dict[str, object]:
    return {
        "activation_pipeline": {
            "prompt_batch_size": 8,
            "buffer_tokens": 65_536,
            "storage_dtype": "bf16",
            "max_buffer_bytes": 1_073_741_824,
            "unit_schedule": "sequential",
            "normalization_scope": "per_unit",
        },
        "sae_unit_defaults": {
            "activation": {"hook": "output"},
            "normalization": {"type": "mean_center", "center": "geometric_median"},
            "sae": {"expansion_factor": 16, "top_k": 64, "auxk_coef": 1.0 / 32.0},
            "training": {
                "steps": 100_000,
                "batch_size_tokens": 4096,
                "lr": 1e-4,
                "compute_dtype": "bf16",
                "optimizer_fused": True,
            },
            "checkpoint": {
                "every_steps": 10_000,
                "keep_optimizer": True,
                "best_keep_optimizer": False,
            },
        },
        "sae_units": [
            {"id": "layer_02", "activation": {"layer": 2}},
            {
                "id": "layer_08_update",
                "activation": {"layer": 8, "hook": "update"},
                "normalization": {"type": "none"},
            },
        ],
        "validation": {
            "enabled": True,
            "every_steps": 10_000,
            "token_count": 1_048_576,
            "batch_size_tokens": 4096,
            "prompt_batch_size": 8,
            "buffer_tokens": 65_536,
            "storage_dtype": "bf16",
            "max_buffer_bytes": 2_147_483_648,
        },
        "logging": {"local_every_steps": 100, "wandb_every_steps": 100},
    }


def test_resolve_multi_sae_plan_merges_defaults_and_normalizes_hooks() -> None:
    plan = resolve_multi_sae_plan(config())

    assert plan.pipeline.prompt_batch_size == 8
    assert plan.pipeline.buffer_tokens == 65_536
    assert plan.pipeline.unit_schedule == "sequential"
    assert plan.pipeline.normalization_scope == "per_unit"
    assert plan.validation.enabled is True
    assert plan.validation.every_steps == 10_000
    assert plan.logging.local_every_steps == 100
    assert plan.logging.wandb_every_steps == 100
    assert plan.steps == 100_000
    assert plan.batch_size_tokens == 4096
    assert [unit.id for unit in plan.units] == ["layer_02", "layer_08_update"]
    assert plan.units[0].activation.hook == "block_output"
    assert plan.units[1].activation.hook == "block_update"
    assert plan.units[0].normalization["type"] == "mean_center"
    assert plan.units[1].normalization["type"] == "none"
    assert plan.units[0].checkpoint["best_keep_optimizer"] is False
    assert {request.key for request in plan.activation_requests} == {
        "layer_02:block_output",
        "layer_08:block_update",
    }


def test_resolve_multi_sae_plan_rejects_unknown_fields() -> None:
    payload = config()
    payload["sae_units"][0]["activation"]["position"] = "output"  # type: ignore[index]

    with pytest.raises(ValueError, match="unknown activation keys"):
        resolve_multi_sae_plan(payload)


def test_resolve_multi_sae_plan_rejects_duplicate_ids() -> None:
    payload = config()
    payload["sae_units"][1]["id"] = "layer_02"  # type: ignore[index]

    with pytest.raises(ValueError, match="ids must be unique"):
        resolve_multi_sae_plan(payload)


def test_resolve_multi_sae_plan_requires_synchronous_units() -> None:
    payload = config()
    payload["sae_units"][1]["training"] = {"steps": 50_000}  # type: ignore[index]

    with pytest.raises(ValueError, match="same training steps"):
        resolve_multi_sae_plan(payload)


def test_resolve_multi_sae_plan_requires_buffer_batch_divisibility() -> None:
    payload = config()
    payload["activation_pipeline"]["buffer_tokens"] = 10_000  # type: ignore[index]

    with pytest.raises(ValueError, match="must be divisible"):
        resolve_multi_sae_plan(payload)


def test_resolve_multi_sae_plan_validates_unit_schedule() -> None:
    payload = config()
    payload["activation_pipeline"]["unit_schedule"] = "threads"  # type: ignore[index]

    with pytest.raises(ValueError, match="unit_schedule"):
        resolve_multi_sae_plan(payload)


def test_resolve_multi_sae_plan_validates_normalization_scope() -> None:
    payload = config()
    payload["activation_pipeline"]["normalization_scope"] = "worker"  # type: ignore[index]

    with pytest.raises(ValueError, match="normalization_scope"):
        resolve_multi_sae_plan(payload)


def test_resolve_multi_sae_plan_validates_shared_validation_buffer() -> None:
    payload = config()
    payload["validation"]["buffer_tokens"] = 10_000  # type: ignore[index]

    with pytest.raises(ValueError, match="validation.buffer_tokens"):
        resolve_multi_sae_plan(payload)


def test_resolve_multi_sae_plan_validates_logging_cadence() -> None:
    payload = config()
    payload["logging"]["wandb_every_steps"] = 0  # type: ignore[index]

    with pytest.raises(ValueError, match="logging cadences"):
        resolve_multi_sae_plan(payload)
