"""The matched-sparsity search: coefficient grid, grid selection and the adaptive rounds."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from dscope.config import load_config
from dscope.train import sparsity_search as search
from dscope.train.config import resolve_multi_sae_plan
from dscope.train.units import MODELS, NORMALIZATIONS, core_unit_config

PROTOCOL = Path(__file__).resolve().parents[3] / "configs" / "paper" / "dictionaries" / "protocol.yaml"


def _grids() -> dict[str, Any]:
    grids: dict[str, Any] = load_config(PROTOCOL)["parameter_tuning"]["coefficient_grids"]
    return grids


# ---------------------------------------------------------------------------
# Coefficient grid
# ---------------------------------------------------------------------------


def test_tuning_matrix_contains_500_unique_block_output_units() -> None:
    units = search.build_tuning_units(_grids())

    assert len(units) == 500
    assert len({unit["id"] for unit in units}) == 500
    assert {unit["activation"]["hook"] for unit in units} == {"block_output"}
    assert {unit["training"]["steps"] for unit in units} == {20_000}
    assert {unit["sae"]["jumprelu_initial_l0"] for unit in units if unit["sae"]["type"] == "jumprelu"} == {100}
    shards = search.shard_tuning_units(units)
    assert len(shards) == 10
    assert {len(shard) for shard in shards.values()} == {50}


def test_tuning_aggregation_requires_and_reduces_the_complete_matrix() -> None:
    units = search.build_tuning_units(_grids())
    summaries = {
        str(unit["id"]): {
            "final_validation_step": 20_000,
            "final_validation_mean_l0": 80.0,
            "final_validation_mse": float(unit["sae"]["sparsity_coefficient"]),
        }
        for unit in units
    }

    results = search.aggregate_tuning_results(units, summaries)

    assert results["candidate_count"] == 500
    assert results["selection_count"] == 100
    assert results["unmatched_count"] == 0
    assert results["incomplete_count"] == 0
    assert len(results["candidates"]) == 500
    assert len(results["selections"]) == 100
    summaries.pop(str(units[0]["id"]))
    with pytest.raises(ValueError, match="exactly 500 summaries"):
        search.aggregate_tuning_results(units, summaries)


def _grid_trials(values: list[tuple[float, float, float]], **overrides: Any) -> list[search.CoefficientTrial]:
    base: dict[str, Any] = {
        "model": "sana_sprint_0.6b",
        "layer": 14,
        "normalization": "rms",
        "sae_type": "vanilla_l1",
        "steps": 20_000,
    }
    return [
        search.CoefficientTrial(
            unit_id=f"trial-{index}",
            coefficient=coefficient,
            validation_mean_l0=mean_l0,
            validation_mse=mse,
            **{**base, **overrides},
        )
        for index, (coefficient, mean_l0, mse) in enumerate(values)
    ]


def test_selection_uses_minimum_mse_inside_target_l0() -> None:
    trials = _grid_trials(
        [(1e-6, 150.0, 0.01), (3e-6, 95.0, 0.04), (1e-5, 80.0, 0.03), (3e-5, 64.0, 0.05), (1e-4, 20.0, 0.10)]
    )

    selected = search.select_tuning_coefficient(trials)

    assert selected.status == "selected"
    assert selected.selected_coefficient == 1e-5
    assert selected.full_training_eligible is True


def test_tuning_trial_uses_explicit_final_20k_validation() -> None:
    unit = search.build_tuning_units(_grids())[0]
    summary = {
        "final_validation_step": 20_000,
        "final_validation_mean_l0": 80.0,
        "final_validation_mse": 0.02,
        "best_validation_mse": 0.01,
    }

    trial = search.coefficient_trial_from_unit_summary(unit, summary)

    assert trial.validation_mse == 0.02
    assert trial.validation_mean_l0 == 80.0
    with pytest.raises(ValueError, match="step 20,000"):
        search.coefficient_trial_from_unit_summary(unit, {**summary, "final_validation_step": 10_000})


def test_tuning_matrix_accepts_global_fallback_grids() -> None:
    global_grids = {
        "vanilla_l1": [1e-6, 3e-6, 1e-5, 3e-5, 1e-4],
        "jumprelu": [1e-5, 1e-4, 1e-3, 1e-2, 1e-1],
    }

    assert len(search.build_tuning_units(global_grids)) == 500


def test_unmatched_tuning_cell_is_preserved_and_not_selected() -> None:
    trials = _grid_trials(
        [(coefficient, 120.0 + index, 0.1) for index, coefficient in enumerate((1e-7, 3e-7, 1e-6, 3e-6, 1e-5))],
        sae_type="jumprelu",
    )

    unmatched = search.select_tuning_coefficient(trials)

    assert unmatched.status == "sparsity_unmatched"
    assert unmatched.selected_coefficient is None
    assert unmatched.full_training_eligible is False


def test_failed_trial_marks_cell_incomplete() -> None:
    trials = [
        search.CoefficientTrial(**{**trial.as_dict(), "status": "failed" if index == 2 else "complete"})
        for index, trial in enumerate(
            _grid_trials([(value, 80.0, 0.1) for value in (1e-4, 3e-4, 1e-3, 3e-3, 1e-2)], sae_type="jumprelu")
        )
    ]

    selection = search.select_tuning_coefficient(trials)

    assert selection.status == "incomplete"
    assert selection.full_training_eligible is False


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"layer": 3}, "unregistered layer"),
        ({"coefficient": 0.0}, "positive"),
        ({"steps": 10_000}, "20,000 steps"),
        ({"validation_mse": -1.0}, "non-negative"),
    ],
)
def test_coefficient_trial_validates_its_fields(changes: dict[str, Any], message: str) -> None:
    trial = _grid_trials([(1e-4, 80.0, 0.1)])[0]
    with pytest.raises(ValueError, match=message):
        search.CoefficientTrial(**{**trial.as_dict(), **changes})


# ---------------------------------------------------------------------------
# Layer-14 adaptive search
# ---------------------------------------------------------------------------


def _trial(model: str, normalization: str, sae_type: str, *, l0: float, index: int) -> search.SparsityTrial:
    return search.SparsityTrial(
        unit_id=f"{model}-{normalization}-{sae_type}-{index}",
        model=model,  # type: ignore[arg-type]
        layer=14,
        normalization=normalization,
        sae_type=sae_type,  # type: ignore[arg-type]
        coefficient=1e-3 * (index + 1),
        initial_l0=None if sae_type == "vanilla_l1" else 100 + index * 100,
        validation_mean_l0=l0,
        validation_mse=float(index + 1),
        source="round1",
    )


def _layer14_cells() -> list[tuple[str, str, str]]:
    return [
        (model, normalization, sae_type)
        for model in MODELS
        for normalization, _ in NORMALIZATIONS
        for sae_type in ("vanilla_l1", "jumprelu")
    ]


def test_round1_uses_64_unique_single_unit_candidates() -> None:
    units = search.build_layer14_round1_units()

    assert len(units) == 64
    assert len({unit["id"] for unit in units}) == 64
    assert {unit["activation"]["layer"] for unit in units} == {14}
    assert {unit["activation"]["hook"] for unit in units} == {"block_output"}
    assert sum(unit["sae"]["type"] == "vanilla_l1" for unit in units) == 30
    assert sum(unit["sae"]["type"] == "jumprelu" for unit in units) == 34
    assert sum(unit["model"] == "sana_sprint_0.6b" for unit in units) == 29
    assert sum(unit["model"] == "nitro_1_pixart_0.6b" for unit in units) == 35
    assert all(unit["checkpoint"]["save_final"] is False for unit in units)
    assert all(unit["training"]["steps"] == 20_000 for unit in units)


def test_round1_core_units_resolve_with_per_unit_normalization() -> None:
    unit = core_unit_config(search.build_layer14_round1_units()[0])
    config = {
        "activation_pipeline": {
            "prompt_batch_size": 8,
            "buffer_tokens": 65_536,
            "normalization_calibration_tokens": 65_536,
            "normalization_scope": "per_unit",
        },
        "validation": {"enabled": True, "every_steps": 20_000, "token_count": 1_048_576},
        "logging": {"local_every_steps": 100, "wandb_every_steps": 250},
        "sae_units": [unit],
    }

    plan = resolve_multi_sae_plan(config)

    assert plan.pipeline.normalization_scope == "per_unit"
    assert plan.steps == 20_000
    assert len(plan.units) == 1


def test_flexible_selection_covers_all_20_cells() -> None:
    trials = []
    for model, normalization, sae_type in _layer14_cells():
        trials.append(_trial(model, normalization, sae_type, l0=120.0, index=0))
        trials.append(_trial(model, normalization, sae_type, l0=80.0, index=1))

    selections = search.select_cells(trials, layers=(14,))

    assert len(selections) == 20
    assert {selection["status"] for selection in selections} == {"selected"}
    assert all(selection["validation_mean_l0"] == 80.0 for selection in selections)


def test_selection_requires_every_cell() -> None:
    trials = [_trial(*cell, l0=80.0, index=0) for cell in _layer14_cells()[1:]]

    with pytest.raises(ValueError, match="do not cover"):
        search.select_cells(trials, layers=(14,))


def test_round2_proposes_two_candidates_per_unmatched_cell() -> None:
    trials = []
    for model, normalization, sae_type in _layer14_cells():
        trials.append(_trial(model, normalization, sae_type, l0=140.0, index=0))
        trials.append(_trial(model, normalization, sae_type, l0=120.0, index=1))

    units = search.propose_layer14_round_units(trials, round_number=2)

    assert len(units) == 40
    assert len({unit["id"] for unit in units}) == 40
    assert all(unit["source"] == "round2" for unit in units)


def test_round2_bounds_noisy_jumprelu_extrapolation() -> None:
    trials = []
    noisy_l0 = (20.0, 35.0, 30.0, 40.0)
    for model, normalization, sae_type in _layer14_cells():
        if model == "nitro_1_pixart_0.6b" and normalization == "none" and sae_type == "jumprelu":
            for index, l0 in enumerate(noisy_l0):
                trial = _trial(model, normalization, sae_type, l0=l0, index=index)
                trials.append(search.SparsityTrial(**{**trial.as_dict(), "initial_l0": 100 * (2**index)}))
        else:
            trials.append(_trial(model, normalization, sae_type, l0=80.0, index=0))

    units = search.propose_layer14_round_units(trials, round_number=2)

    assert len(units) == 2
    initial_l0_values = [unit["sae"]["jumprelu_initial_l0"] for unit in units]
    assert len(set(initial_l0_values)) == 2
    assert min(initial_l0_values) > 800
    assert max(initial_l0_values) < 18_432


def test_fallback_round_uses_unique_round_identity() -> None:
    trials = []
    for model, normalization, sae_type in _layer14_cells():
        trials.append(_trial(model, normalization, sae_type, l0=140.0, index=0))
        trials.append(_trial(model, normalization, sae_type, l0=120.0, index=1))

    units = search.propose_layer14_round_units(trials, round_number=3)

    assert len(units) == 40
    assert len({unit["id"] for unit in units}) == 40
    assert all("__autotune_r3_" in unit["id"] for unit in units)
    assert all(unit["source"] == "round3" for unit in units)
    with pytest.raises(ValueError, match="at least 2"):
        search.propose_layer14_round_units(trials, round_number=1)


def test_target_grid_proposes_three_distinct_candidates_for_unmatched_cell() -> None:
    trials = []
    target = ("nitro_1_pixart_0.6b", "none", "jumprelu")
    for model, normalization, sae_type in _layer14_cells():
        if (model, normalization, sae_type) == target:
            for index, (initial_l0, l0) in enumerate(((100, 30.0), (400, 60.0), (800, 120.0))):
                trial = _trial(model, normalization, sae_type, l0=l0, index=index)
                trials.append(search.SparsityTrial(**{**trial.as_dict(), "initial_l0": initial_l0}))
        else:
            trials.append(_trial(model, normalization, sae_type, l0=80.0, index=0))

    units = search.propose_layer14_target_grid_units(trials, round_number=6)

    assert len(units) == 3
    assert len({unit["sae"]["jumprelu_initial_l0"] for unit in units}) == 3
    assert all("__autotune_r6_" in unit["id"] for unit in units)
    assert all(unit["source"] == "round6" for unit in units)


def test_baseline_recovery_requires_100_layer14_rows() -> None:
    rows = [
        {
            "unit_id": f"{model}-{normalization}-{sae_type}-{index}",
            "model": model,
            "layer": 14,
            "normalization": normalization,
            "sae_type": sae_type,
            "coefficient": 10 ** (-5 + index),
            "validation_mean_l0": 80.0,
            "validation_mse": 1.0,
        }
        for model, normalization, sae_type in _layer14_cells()
        for index in range(5)
    ]

    recovered = search.baseline_trials(rows, layers=(14,))

    assert len(recovered) == 100
    assert sum(trial.initial_l0 == 100 for trial in recovered) == 50
    with pytest.raises(ValueError, match="expected 100"):
        search.baseline_trials([*rows, rows[0]], layers=(14,))


# ---------------------------------------------------------------------------
# Layers 2, 8, 20 and 26
# ---------------------------------------------------------------------------


def _baseline_trials(*, matched_cell: tuple[str, int, str, str] | None = None) -> list[search.SparsityTrial]:
    trials: list[search.SparsityTrial] = []
    for model in MODELS:
        for layer in search.REMAINING_LAYERS:
            for normalization, _ in NORMALIZATIONS:
                for sae_type in ("vanilla_l1", "jumprelu"):
                    for index, coefficient in enumerate((1e-5, 1e-4, 1e-3, 1e-2, 1e-1)):
                        key = (model, layer, normalization, sae_type)
                        if key == matched_cell and index == 2:
                            l0 = 80.0
                        elif sae_type == "vanilla_l1":
                            l0 = (800.0, 400.0, 250.0, 160.0, 120.0)[index]
                        else:
                            l0 = 24.0 + index * 0.1
                        trials.append(
                            search.SparsityTrial(
                                unit_id=f"baseline-{model}-{layer}-{normalization}-{sae_type}-{index}",
                                model=model,
                                layer=layer,
                                normalization=normalization,
                                sae_type=sae_type,  # type: ignore[arg-type]
                                coefficient=coefficient,
                                initial_l0=100 if sae_type == "jumprelu" else None,
                                validation_mean_l0=l0,
                                validation_mse=float(index + 1),
                                source="baseline",
                            )
                        )
    return trials


def _reference_trials() -> list[search.SparsityTrial]:
    return [
        search.SparsityTrial(
            unit_id=f"reference-{model}-{normalization}-{index}",
            model=model,
            layer=14,
            normalization=normalization,
            sae_type="jumprelu",
            coefficient=1e-4,
            initial_l0=initial_l0,
            validation_mean_l0=24.0 * (initial_l0 / 100) ** 0.4,
            validation_mse=float(index + 1),
            source="reference",
        )
        for model in MODELS
        for normalization, _ in NORMALIZATIONS
        for index, initial_l0 in enumerate((100, 400, 1600, 6400))
    ]


def test_legacy_reference_rows_require_explicit_default_layer() -> None:
    row = _reference_trials()[0].as_dict()
    row.pop("layer")

    loaded = search.trials_from_rows([row], default_layer=14)

    assert loaded[0].layer == 14
    with pytest.raises(ValueError, match="default_layer"):
        search.trials_from_rows([row])


def test_initial_proposal_skips_matched_cells_and_emits_dense_candidates() -> None:
    matched = ("sana_sprint_0.6b", 2, "none", "vanilla_l1")
    units = search.propose_remaining_initial_units(_baseline_trials(matched_cell=matched), _reference_trials())

    assert len(units) == 79 * 8
    assert len({unit["id"] for unit in units}) == len(units)
    assert {unit["layer"] for unit in units} == set(search.REMAINING_LAYERS)
    assert {unit["proposal_slot"] for unit in units} == set(range(8))
    assert not any(
        (unit["model"], unit["layer"], unit["normalization_id"], unit["sae_type"]) == matched for unit in units
    )
    jump_values = [int(unit["sae"]["jumprelu_initial_l0"]) for unit in units if unit["sae_type"] == "jumprelu"]
    assert min(jump_values) > 100


def test_remaining_layer_stages_reject_layer_14() -> None:
    with pytest.raises(ValueError, match="drawn from"):
        search.propose_remaining_initial_units(_baseline_trials(), _reference_trials(), layers=(14,))


def test_four_layer_bundle_resolves_as_one_shared_activation_plan() -> None:
    units = search.propose_remaining_initial_units(_baseline_trials(), _reference_trials())
    bundle = [
        core_unit_config(unit)
        for unit in units
        if unit["model"] == "sana_sprint_0.6b"
        and unit["normalization_id"] == "none"
        and unit["sae_type"] == "jumprelu"
        and unit["proposal_slot"] == 0
    ]
    config = {
        "activation_pipeline": {
            "prompt_batch_size": 8,
            "buffer_tokens": 65_536,
            "normalization_calibration_tokens": 65_536,
            "normalization_scope": "per_unit",
            "max_buffer_bytes": 1_073_741_824,
            "unit_schedule": "sequential",
        },
        "validation": {
            "enabled": True,
            "every_steps": 20_000,
            "token_count": 1_048_576,
            "batch_size_tokens": 4096,
            "buffer_tokens": 65_536,
            "max_buffer_bytes": 1_073_741_824,
        },
        "sae_units": bundle,
    }

    plan = resolve_multi_sae_plan(config)

    assert len(plan.units) == 4
    assert len(plan.activation_requests) == 4
    assert {request.layer for request in plan.activation_requests} == set(search.REMAINING_LAYERS)


def test_adaptive_round_uses_local_multi_layer_response_curves() -> None:
    trials = _baseline_trials()
    initial_units = search.propose_remaining_initial_units(trials, _reference_trials())
    for unit in initial_units:
        target = float(unit["target_l0"] or 82.0)
        trials.append(
            search.SparsityTrial(
                unit_id=unit["id"],
                model=unit["model"],
                layer=unit["layer"],
                normalization=unit["normalization_id"],
                sae_type=unit["sae_type"],
                coefficient=float(unit["sae"]["sparsity_coefficient"]),
                initial_l0=unit["sae"]["jumprelu_initial_l0"],
                validation_mean_l0=target + 40.0,
                validation_mse=1.0,
                source="remaining_round1",
            )
        )

    next_units = search.propose_remaining_target_grid_units(trials, round_number=2)
    selections = search.select_cells(trials, layers=search.REMAINING_LAYERS)

    assert len(selections) == 80
    assert len(next_units) == 80 * 8
    assert all(unit["source"] == "remaining_round2" for unit in next_units)
