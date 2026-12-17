"""Golden equivalence of the unit matrix and the matched-sparsity search (group ``units``).

Covers every ``units/`` case: the 150 formal units the paper's SAEs were trained with, the
coefficient grid, grid selection, and the layer-14 and layer 2/8/20/26 adaptive searches.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import yaml
from golden_support import GoldenCase, GoldenStore

from dscope.train import sparsity_search as search
from dscope.train.config import SAEUnitSpec
from dscope.train.multi import build_unit_trainer_config
from dscope.train.units import (
    LAYERS,
    MODELS,
    NORMALIZATIONS,
    SAE_TYPES,
    build_formal_units,
    core_unit_config,
    expand_protocol,
    formal_unit,
    full_unit_id,
    load_formal_units,
    normalization_config,
    selection_from_row,
    tuned_cells,
    tuning_unit_id,
)

DICTIONARIES = Path(__file__).resolve().parents[2] / "configs" / "paper" / "dictionaries"
FORMAL_CASE = "units/dictionaries/formal_150_core_configs"
COVERED_CASES = {
    FORMAL_CASE,
    "units/search/tuning_matrix",
    "units/search/coefficient_selection",
    "units/sparsity_search/layer14_autotune",
    "units/sparsity_search/multilayer_autotune",
}
# Worker sharding and W&B grouping of the grid are execution concerns that were not ported.
TUNING_EXECUTION_KEYS = {"worker_shards", "wandb_groups", "execution_manifest"}


def _check_without(golden: GoldenStore, case: GoldenCase, actual: dict[str, Any], *, skipped: set[str]) -> None:
    """Compare every output except ``skipped``, which must be exactly the outputs not produced."""
    expected = case.outputs()
    assert set(expected) - set(actual) == skipped
    golden.check(case, {**actual, **{key: expected[key] for key in skipped}})


def _formal_rows(units: list[dict[str, Any]]) -> dict[str, Any]:
    rows = []
    for unit in units:
        core = core_unit_config(unit)
        spec = SAEUnitSpec.from_mapping(core)
        rows.append(
            {
                "id": core["id"],
                "core": core,
                "resolved_unit": spec.as_dict(),
                "trainer_config": build_unit_trainer_config(spec, input_dim=1152, device="cuda").as_dict(),
            }
        )
    return {"unit_ids": [row["id"] for row in rows], "units": rows}


def _golden_selections(case: GoldenCase) -> list[dict[str, Any]]:
    """Layer 14 from the committed selections, layers 2/8/20/26 from the frozen selection table."""
    layer14 = yaml.safe_load(case.path("inputs/layer14_selections.yaml").read_text(encoding="utf-8"))
    with case.path("inputs/remaining_selections.csv").open(newline="", encoding="utf-8") as handle:
        remaining = [selection_from_row(row) for row in csv.DictReader(handle)]
    assert len(layer14["selections"]) == 20 and len(remaining) == 80
    assert all(row["status"] == "selected" for row in remaining)
    return [*layer14["selections"], *remaining]


def test_every_units_case_is_covered(golden: GoldenStore) -> None:
    assert set(golden.ids("units/")) == COVERED_CASES


def test_formal_150_units_from_frozen_selections(golden: GoldenStore) -> None:
    case = golden.case(FORMAL_CASE)
    units = build_formal_units(_golden_selections(case))

    assert [unit["id"] for unit in units] == [
        full_unit_id(model, layer, norm, sae)
        for model in MODELS
        for layer in LAYERS
        for norm, _ in NORMALIZATIONS
        for sae in SAE_TYPES
    ]
    golden.check(case, _formal_rows(units))


def test_layer14_formal_units_match_the_per_model_builder(golden: GoldenStore) -> None:
    case = golden.case(FORMAL_CASE)
    layer14 = yaml.safe_load(case.path("inputs/layer14_selections.yaml").read_text(encoding="utf-8"))["selections"]
    expected = {row["id"]: row["core"] for row in case.outputs()["units"]}

    for model in MODELS:
        units = build_formal_units(layer14, model=model, layers=(14,))
        assert len(units) == 15
        assert all(core_unit_config(unit) == expected[unit["id"]] for unit in units)


def test_committed_units_file_expands_to_the_golden_150_units(golden: GoldenStore) -> None:
    case = golden.case(FORMAL_CASE)

    golden.check(case, _formal_rows(load_formal_units(DICTIONARIES / "units.yaml")))

    expanded = expand_protocol(DICTIONARIES / "protocol.yaml")
    by_id = {unit["id"]: unit for config in expanded.jobs.values() for unit in config["sae_units"]}
    assert expanded.manifest["unit_ids"] == case.outputs()["unit_ids"]
    assert sorted(by_id) == sorted(case.outputs()["unit_ids"])
    golden.check(case, _formal_rows([by_id[unit_id] for unit_id in case.outputs()["unit_ids"]]))


def test_committed_units_file_transcribes_the_frozen_selections(golden: GoldenStore) -> None:
    case = golden.case(FORMAL_CASE)
    committed = yaml.safe_load((DICTIONARIES / "units.yaml").read_text(encoding="utf-8"))
    entries = {entry["id"]: entry for entry in committed["units"]}
    fields = {
        "selected_coefficient": "sparsity_coefficient",
        "selected_initial_l0": "jumprelu_initial_l0",
        "validation_mean_l0": "validation_mean_l0",
        "validation_mse": "validation_mse",
        "selected_unit_id": "selected_trial",
        "candidate_count": "candidate_count",
    }
    compared = 0
    for selection in _golden_selections(case):
        entry = entries[
            full_unit_id(selection["model"], selection["layer"], selection["normalization"], selection["sae_type"])
        ]
        for source_key, entry_key in fields.items():
            if source_key in selection:
                assert entry.get(entry_key) == selection[source_key], (entry["id"], entry_key)
                compared += 1
    assert compared == 20 * 4 + 80 * 6
    layer14_record = yaml.safe_load(case.path("inputs/layer14_selections.yaml").read_text(encoding="utf-8"))[
        "selection"
    ]
    assert committed["selection_results"][0]["results_sha256"] == layer14_record["results_sha256"]
    assert committed["selection_results"][1]["table_sha256"] == case.params["remaining_selections"]["sha256"]


def _protocol_grids() -> dict[str, Any]:
    protocol = yaml.safe_load((DICTIONARIES / "protocol.yaml").read_text(encoding="utf-8"))
    grids: dict[str, Any] = protocol["parameter_tuning"]["coefficient_grids"]
    return grids


def test_tuning_matrix(golden: GoldenStore) -> None:
    case = golden.case("units/search/tuning_matrix")
    units = search.build_tuning_units(_protocol_grids())
    shards = search.shard_tuning_units(units)

    actual = {
        "units": units,
        "model_layer_jobs": {
            f"{model}|{layer}": [unit["id"] for unit in rows] for (model, layer), rows in shards.items()
        },
        "tuned_cells_count": len(tuned_cells((2, 14), allowed_layers=LAYERS)),
        "normalization_config": {name: normalization_config(name) for name, _ in NORMALIZATIONS},
        "tuning_unit_id": tuning_unit_id("sana_sprint_0.6b", 2, "rms", "jumprelu", 3),
    }
    _check_without(golden, case, actual, skipped=TUNING_EXECUTION_KEYS)


def _grid_formal_units(selections: list[search.CoefficientSelection]) -> list[dict[str, Any]]:
    """The legacy grid-path formal builder, expressed with the ported per-unit config.

    It skipped cells without a selection and ran every JumpReLU unit at the grid's
    ``jumprelu_initial_l0 = 100``. The paper's units were not built this way: they use the
    initial L0 selected by the adaptive search (``units.yaml``).
    """
    by_cell = {(s.model, s.layer, s.normalization, s.sae_type): s for s in selections}
    units = []
    for model in MODELS:
        for layer in LAYERS:
            for norm, _ in NORMALIZATIONS:
                for sae_type in SAE_TYPES:
                    coefficient = 0.0
                    if sae_type != "topk":
                        selection = by_cell[(model, layer, norm, sae_type)]
                        if not selection.full_training_eligible:
                            continue
                        assert selection.selected_coefficient is not None
                        coefficient = selection.selected_coefficient
                    units.append(
                        formal_unit(
                            model=model,
                            layer=layer,
                            normalization_id=norm,
                            sae_type=sae_type,
                            sparsity_coefficient=coefficient,
                            jumprelu_initial_l0=search.GRID_JUMPRELU_INITIAL_L0 if sae_type == "jumprelu" else None,
                        )
                    )
    return units


def test_coefficient_selection(golden: GoldenStore) -> None:
    case = golden.case("units/search/coefficient_selection")
    summaries = case.inputs()["summaries"]
    units = search.build_tuning_units(_protocol_grids())
    aggregate = search.aggregate_tuning_results(units, summaries)
    unit_map = {str(unit["id"]): unit for unit in units}
    grouped: dict[tuple[Any, ...], list[search.CoefficientTrial]] = {}
    for unit_id in sorted(unit_map):
        trial = search.coefficient_trial_from_unit_summary(unit_map[unit_id], summaries[unit_id])
        grouped.setdefault((trial.model, trial.layer, trial.normalization, trial.sae_type), []).append(trial)
    selections = [search.select_tuning_coefficient(grouped[key]) for key in sorted(grouped)]
    base = grouped[sorted(grouped)[0]]
    crafted = {
        "tie_on_mse_lower_coefficient_wins": [
            search.CoefficientTrial(**{**trial.as_dict(), "validation_mean_l0": 70.0, "validation_mse": 0.5})
            for trial in base
        ],
        "unmatched": [search.CoefficientTrial(**{**trial.as_dict(), "validation_mean_l0": 150.0}) for trial in base],
        "incomplete": [
            search.CoefficientTrial(**{**trial.as_dict(), "status": "failed" if i == 2 else "complete"})
            for i, trial in enumerate(base)
        ],
        "boundary_64_and_100": [
            search.CoefficientTrial(
                **{
                    **trial.as_dict(),
                    "validation_mean_l0": [63.999, 64.0, 100.0, 100.001, 80.0][i],
                    "validation_mse": [0.1, 0.4, 0.3, 0.05, 0.35][i],
                }
            )
            for i, trial in enumerate(base)
        ],
    }

    golden.check(
        case,
        {
            "aggregate": aggregate,
            "selections": [selection.as_dict() for selection in selections],
            "formal_units": _grid_formal_units(selections),
            "crafted": {name: search.select_tuning_coefficient(trials).as_dict() for name, trials in crafted.items()},
        },
    )


def test_paper_units_do_not_use_the_grid_initial_l0() -> None:
    """The legacy grid-path builder's JumpReLU initial L0 of 100 is not what was trained."""
    units = load_formal_units(DICTIONARIES / "units.yaml")
    initial_l0 = [unit["sae"]["jumprelu_initial_l0"] for unit in units if unit["sae"]["type"] == "jumprelu"]

    assert len(initial_l0) == 50
    assert sum(value != search.GRID_JUMPRELU_INITIAL_L0 for value in initial_l0) == 44


def test_layer14_autotune(golden: GoldenStore) -> None:
    case = golden.case("units/sparsity_search/layer14_autotune")
    inputs = case.inputs()
    layers = (search.REFERENCE_LAYER,)
    baseline = search.baseline_trials(inputs["candidate_rows"], layers=layers)
    round1_trials = search.trials_from_rows(inputs["round1_trials"], default_layer=search.REFERENCE_LAYER)
    trials = baseline + round1_trials
    round1 = search.build_layer14_round1_units()
    points_up = [(10.0, 20.0), (40.0, 50.0), (80.0, 45.0), (160.0, 120.0)]
    points_down = [(1e-4, 200.0), (1e-3, 90.0), (1e-2, 30.0)]

    golden.check(
        case,
        {
            "round1_units": round1,
            "baseline_count": len(baseline),
            "selections": search.select_cells(trials, layers=layers),
            "round2_units": search.propose_layer14_round_units(trials, round_number=2),
            "target_grid_round3": search.propose_layer14_target_grid_units(trials, round_number=3),
            "predictions": {
                "increasing_bracketed": search.predict_target(points_up, increasing=True),
                "increasing_extrapolate_up": search.predict_target([(10.0, 20.0), (20.0, 30.0)], increasing=True),
                "decreasing_bracketed": search.predict_target(points_down, increasing=False),
                "decreasing_extrapolate": search.predict_target(
                    [(1e-4, 50.0), (1e-3, 40.0)], increasing=False, target_l0=96
                ),
                "flat_pair_geometric_mean": search.predict_target([(10.0, 80.0), (40.0, 80.0)], increasing=True),
            },
            "helpers": {
                "monotone_up": search.monotone_points(points_up, increasing=True),
                "bounded_float": [search.bounded_coefficient(v) for v in (1e-9, 0.5, 3.0)],
                "bounded_initial_l0": [search.bounded_initial_l0(v) for v in (3.0, 101.0, 99_999.0)],
                "bounded_float_pair": [search.bounded_coefficient_pair(v) for v in (0.01, 1.0)],
                "bounded_initial_l0_pair": [search.bounded_initial_l0_pair(v) for v in (9.0, 400.0, 18_424.0)],
            },
        },
    )
    # The round-1 trials were built from the round-1 units by the trial parser.
    for unit, trial in zip(round1, round1_trials, strict=True):
        summary = {
            "final_validation_step": 20_000,
            "final_validation_mean_l0": trial.validation_mean_l0,
            "final_validation_mse": trial.validation_mse,
        }
        assert search.trial_from_summary(unit, summary) == trial


def test_multilayer_autotune(golden: GoldenStore) -> None:
    case = golden.case("units/sparsity_search/multilayer_autotune")
    inputs = case.inputs()
    baseline = search.baseline_trials(inputs["candidate_rows"], layers=search.REMAINING_LAYERS)
    reference = search.trials_from_rows(inputs["reference"])
    follow = search.trials_from_rows(inputs["follow_up_trials"])
    initial = search.propose_remaining_initial_units(baseline, reference)

    golden.check(
        case,
        {
            "selections": search.select_cells(baseline, layers=search.REMAINING_LAYERS),
            "initial_units": initial,
            "round2_units": search.propose_remaining_target_grid_units(baseline + follow, round_number=2),
        },
    )
    for unit, trial in zip(initial, follow, strict=True):
        summary = {
            "final_validation_step": 20_000,
            "final_validation_mean_l0": trial.validation_mean_l0,
            "final_validation_mse": trial.validation_mse,
        }
        assert search.trial_from_summary(unit, summary) == trial
