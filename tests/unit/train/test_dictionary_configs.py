"""The committed dictionary configs under ``configs/paper/dictionaries`` match the code and the paper."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from dscope.config import load_config
from dscope.data.prompts import PromptRecord, partition_prompts
from dscope.train import sparsity_search as search
from dscope.train.units import LAYERS, MODELS, NORMALIZATIONS, SAE_TYPES, TARGET_L0_MAX, TARGET_L0_MIN

DICTIONARIES = Path(__file__).resolve().parents[3] / "configs" / "paper" / "dictionaries"
ENCODER_REVISIONS = [
    ("dinov3_vitl16", "ea8dc2863c51be0a264bab82070e3e8836b02d51"),
    ("siglip2_so400m", "dd658faac399427308559e2c3ac1e99cbe43845d"),
]


def _load(name: str) -> dict[str, Any]:
    return load_config(DICTIONARIES / name)


def test_protocol_locks_the_matrix_counts_and_grids() -> None:
    protocol = _load("protocol.yaml")
    matrix = protocol["matrix"]

    assert matrix["models"] == list(MODELS)
    assert matrix["layers"] == list(LAYERS)
    assert matrix["sae_types"] == list(SAE_TYPES)
    assert [
        {key: value for key, value in normalization.items() if key != "id"}
        for normalization in matrix["normalizations"]
    ] == [config for _, config in NORMALIZATIONS]
    assert [normalization["id"] for normalization in matrix["normalizations"]] == [name for name, _ in NORMALIZATIONS]
    assert matrix["expected_full_training_units"] == 150
    tuning = protocol["parameter_tuning"]
    assert tuning["expected_trials"] == 500
    assert tuning["normalization_scope"] == "per_unit"
    assert tuning["validation"]["token_count_per_unit"] == 1_048_576
    assert tuning["target_validation_mean_l0"] == [TARGET_L0_MIN, TARGET_L0_MAX]
    assert tuning["jumprelu_initial_l0"] == search.GRID_JUMPRELU_INITIAL_L0
    assert tuning["unmatched_policy"] == "preserve_and_mark_sparsity_unmatched_do_not_full_train"
    grids = tuning["coefficient_grids"]
    assert grids["sana_sprint_0.6b"]["rms"]["vanilla_l1"] == [1e-5, 3e-5, 1e-4, 3e-4, 1e-3]
    assert grids["nitro_1_pixart_0.6b"]["none"]["vanilla_l1"] == [1e-5, 3e-5, 1e-4, 3e-4, 1e-3]
    assert grids["sana_sprint_0.6b"]["none"]["jumprelu"] == [1e-5, 1e-4, 1e-3, 1e-2, 1e-1]
    assert protocol["evaluation"]["layernorm_reconstruction_spaces"] == ["normalized_space"]


def test_protocol_training_block_matches_the_paper_table() -> None:
    """App. B, Tab. 3: width, k, AuxK, optimizer schedule, calibration and checkpoint cadence."""
    protocol = _load("protocol.yaml")
    training = protocol["training"]

    assert training["expansion_factor"] == 16
    assert training["top_k"] == 64
    assert training["auxk_coefficient"] == 1 / 32
    assert training["learning_rate"] == 1e-4
    assert training["steps"] == 100_000
    assert training["batch_size_tokens"] == 4096
    assert training["examples_until_dead"] == 256_000
    assert training["normalization_calibration_tokens"] == 65_536
    assert protocol["parameter_tuning"]["jumprelu_threshold_calibration_tokens"] == 4096
    assert protocol["parameter_tuning"]["sparsity_coefficient_warmup_steps"] == 10_000
    dataset = protocol["prompt_dataset"]
    assert dataset["materialized_rows"] == 500_000
    assert (dataset["validation_fraction"], dataset["evaluation_fraction"]) == (0.025, 0.025)
    assert protocol["training_jobs"]["validation"]["every_steps"] == 10_000


def test_protocol_names_the_released_prompt_corpus_and_its_three_way_partition() -> None:
    """The paper's corpus is the released 500k file with a 475k / 12.5k / 12.5k partition, not configs/data."""
    protocol = _load("protocol.yaml")
    dataset = protocol["prompt_dataset"]

    assert dataset["release"] == {
        "repository": "jiahaozhang2003/D-Scope-TrainingPrompts-ReLAION-COCO",
        "repo_type": "dataset",
        "revision": "9015d60b893a97d5b0df77e7d9f210a2c687f10b",
        "path": "data/laion_coco_prompts_500k.jsonl",
    }
    assert protocol["training_jobs"]["prompt_path"] == dataset["release"]["path"]
    records = [PromptRecord(id=str(index), prompt="p", metadata={}) for index in range(dataset["materialized_rows"])]
    train, validation, evaluation = partition_prompts(
        records,
        validation_fraction=dataset["validation_fraction"],
        evaluation_fraction=dataset["evaluation_fraction"],
        seed=dataset["split_seed"],
    )
    partition = {"train": len(train), "validation": len(validation), "evaluation": len(evaluation)}
    assert partition == dataset["partition_rows"] == {"train": 475_000, "validation": 12_500, "evaluation": 12_500}
    # The generic data config keeps its legacy two-way split and is documented as not the paper's corpus.
    generic = load_config(DICTIONARIES.parents[1] / "data" / "laion_coco_prompts.yaml")
    assert generic["validation_fraction"] == 0.05 and "evaluation_fraction" not in generic


def test_protocol_carries_no_execution_or_tracking_identity() -> None:
    protocol = _load("protocol.yaml")

    assert not {"experiment", "execution", "storage", "provenance", "wandb"} & set(protocol)
    wandb = protocol["training_jobs"]["wandb"]
    assert wandb["enabled"] is False
    assert not {"entity", "id"} & set(wandb)


def test_layer14_search_config_matches_the_code() -> None:
    config = _load("sparsity_search/layer_14.yaml")

    assert config["scope"]["layer"] == search.REFERENCE_LAYER
    assert config["scope"]["expected_cells"] == 20
    assert config["target"]["validation_mean_l0"] == [TARGET_L0_MIN, TARGET_L0_MAX]
    assert config["target"]["interpolation_center"] == search.TARGET_L0_CENTER
    assert config["training"]["steps"] == search.TUNING_STEPS
    assert config["training"]["validation_tokens_per_unit"] == 1_048_576
    assert config["round_1"]["expected_candidates"] == len(search.build_layer14_round1_units())
    assert tuple(config["round_1"]["vanilla_l1"]["multipliers"]) == search.LAYER14_VANILLA_MULTIPLIERS
    assert config["round_1"]["jumprelu"]["fixed_sparsity_coefficient"] == search.JUMPRELU_DEFAULT_COEFFICIENT
    assert config["round_2"]["candidates_per_cell"] == 2
    assert tuple(config["fallback_rounds"]["final_round_target_grid"]) == search.LAYER14_TARGET_GRID
    assert config["reuse"]["baseline_candidate_count"] == 100


def test_remaining_layer_search_config_matches_the_code() -> None:
    config = _load("sparsity_search/remaining_layers.yaml")

    assert tuple(config["scope"]["layers"]) == search.REMAINING_LAYERS
    assert config["scope"]["reference_layer"] == search.REFERENCE_LAYER
    assert config["scope"]["expected_cells"] == 80
    assert tuple(config["target"]["proposal_targets"]) == search.REMAINING_TARGET_GRID
    assert config["execution_contract"]["share_one_dit_forward_across_requested_layers"] is True
    assert config["training"]["normalization_scope"] == "per_unit"


@pytest.mark.parametrize(("name", "model", "grid"), [("sana", MODELS[0], [32, 32]), ("nitro", MODELS[1], [64, 64])])
def test_evaluation_configs_are_pinned_and_matched_across_models(name: str, model: str, grid: list[int]) -> None:
    config = _load(f"evaluation_{name}.yaml")
    other = _load(f"evaluation_{'nitro' if name == 'sana' else 'sana'}.yaml")
    protocol = config["post_training_evaluation"]
    semantic = config["semantic_coherence"]
    wandb = config["wandb"]

    assert protocol == other["post_training_evaluation"]
    assert protocol["source_split"] == "evaluation"
    assert protocol["checkpoint_role"] == "best"
    assert protocol["image_count"] == 1000
    assert protocol["semantic_feature_sample_count"] == 184
    assert semantic["top_units"] == 64
    assert semantic["crop"] == {"token_grid": grid, "scale_in_token_cells": 4.0}
    assert grid == _load("protocol.yaml")["models"][model]["token_grid"]
    assert [(encoder["name"], encoder["revision"]) for encoder in semantic["encoders"]] == ENCODER_REVISIONS
    assert semantic["encoders"] == other["semantic_coherence"]["encoders"]
    # Off in the shipped configs (the `wandb` extra is optional); the paper runs logged offline.
    assert wandb["enabled"] is False
    assert {key: wandb[key] for key in ("mode", "resume", "job_type")} == {
        "mode": "offline",
        "resume": "never",
        "job_type": "sae-evaluation",
    }
    assert wandb["run_name"] != other["wandb"]["run_name"]
    assert not {"entity", "id"} & set(wandb)


@pytest.mark.parametrize("name", ["sana", "nitro"])
def test_evaluation_runs_cover_the_75_units_of_one_model(name: str) -> None:
    config = _load(f"evaluation_{name}.yaml")
    runs = config["runs"]
    published = load_config(DICTIONARIES.parent / "steering_benchmark" / "units.yaml")["families"][name]
    assert config["checkpoints"] == {
        "repository": published["checkpoint_repository"],
        "revision": published["checkpoint_revision"],
    }

    assert [run["layers"] for run in runs] == [[14], [2, 8, 20, 26]]
    assert sum(run["expected_unit_count"] for run in runs) == 75
    assert len({run["model"] for run in runs}) == 1
    layer14, remaining = runs
    assert layer14["expected_unit_count"] == 15
    assert remaining["expected_unit_count"] == 60
    assert remaining["merge_with_layer14"] is True
    assert all("source_revisions" not in run for run in runs)
    assert remaining["merge_contract"] == {
        "expected_prompt_sha256": _load("protocol.yaml")["prompt_dataset"]["materialized_sha256"],
        "expected_prompt_ids_sha256": "b5b89870226235faf385428315f2da419f4c5735922b13b57064854483cf8e20",
    }
