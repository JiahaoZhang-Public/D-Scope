"""Paper-table aggregation of style-suppression evaluations on synthetic inputs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from dscope.applications.suppression import aggregate, load_config, runner

CONFIGS = Path(__file__).resolve().parents[4] / "configs" / "paper" / "style_suppression"
OBJECTS = ("Architectures", "Birds", "Cats", "Dogs", "Flowers", "Horses", "Human", "Trees")
SEEDS = (188, 288, 588, 688, 888)


def _units() -> tuple[runner.Unit, ...]:
    return runner.load_units(CONFIGS / "units.yaml")


def _summary() -> list[dict[str, Any]]:
    rows = []
    for position, unit in enumerate(_units()):
        for index, style in enumerate(aggregate.COMMON_STYLES):
            for condition in runner.CONDITIONS:
                shift = 0.0 if condition == "targeted" else 0.5
                rows.append(
                    {
                        "model": unit.family,
                        "unit_id": unit.unit_id,
                        "target_style": style,
                        "condition": condition,
                        "ua": abs(np.sin(position + index + shift)),
                        "ira": 0.85 + 0.01 * (position % 10) + 0.001 * index,
                        "cra": 0.95 - 0.01 * (position % 3),
                        "target_probability_drop": 0.1 * index - shift,
                        "target_examples": 40,
                        "retention_examples": 360,
                        "plain_examples": 40,
                    }
                )
    return rows


def _gates() -> dict[str, dict[str, Any]]:
    return {
        model: {
            "per_style_accuracy": {style: 0.9 + 0.01 * index for index, style in enumerate(aggregate.COMMON_STYLES)},
            "plain_object_accuracy": 0.925,
        }
        for model in ("sana", "nitro")
    }


def test_units_parse_into_normalization_and_family() -> None:
    assert aggregate.parse_unit("sana_sprint_0.6b__layer_14__mean_center_geometric_median__topk") == (
        "mean_center_geometric_median",
        "topk",
    )
    assert aggregate.parse_unit("nitro_1_pixart_0.6b__layer_14__mean_center_mean__jumprelu") == (
        "mean_center_mean",
        "jumprelu",
    )
    with pytest.raises(ValueError, match="cannot parse"):
        aggregate.parse_unit("x__layer_14__unknown__topk")


def test_summary_validation_requires_the_full_unique_grid() -> None:
    summary = _summary()
    aggregate.validate_summary(summary)
    with pytest.raises(ValueError, match="600 unique"):
        aggregate.validate_summary(summary[:-1] + summary[:1])


def test_per_style_rows_pair_the_mismatched_control_and_baseline() -> None:
    summary = _summary()
    per_style = aggregate.build_per_style(summary, _gates())

    assert len(per_style) == 300
    row = next(row for row in per_style if row["unit_id"].endswith("__none__topk") and row["model"] == "sana")
    targeted = next(
        value
        for value in summary
        if value["unit_id"] == row["unit_id"] and value["target_style"] == row["target_style"]
    )
    control = next(
        value
        for value in summary
        if value["unit_id"] == row["unit_id"]
        and value["target_style"] == row["target_style"]
        and value["condition"] == "mismatched"
    )
    assert row["ua"] == targeted["ua"]
    assert row["mismatched_ua"] == control["ua"]
    assert row["probability_specificity"] == targeted["target_probability_drop"] - control["target_probability_drop"]
    assert row["baseline_apparent_ua"] == pytest.approx(0.1)
    assert (row["normalization"], row["sae_family"]) == ("none", "topk")
    keys = [(row["model"], row["normalization"], row["sae_family"], row["target_style"]) for row in per_style]
    assert keys == sorted(keys)
    with pytest.raises(ValueError, match="missing mismatched"):
        aggregate.build_per_style([value for value in summary if value is not control], _gates())


def test_per_sae_rows_average_the_ten_styles() -> None:
    per_style = aggregate.build_per_style(_summary(), _gates())
    per_sae = aggregate.build_per_sae(per_style)

    assert len(per_sae) == 30
    first = per_sae[0]
    values = [row["ua"] for row in per_style if row["unit_id"] == first["unit_id"]]
    assert first["ua"] == float(np.mean(values))
    assert first["ua_std_across_styles"] == float(np.std(values, ddof=1))


def test_configurations_select_the_best_preserving_sae() -> None:
    per_style = aggregate.build_per_style(_summary(), _gates())
    configurations = aggregate.build_configurations(per_style)

    for model in ("sana", "nitro"):
        group = [row for row in configurations if row["model"] == model]
        eligible = [row for row in group if row["ira"] >= 0.9 and row["cra"] >= 0.9]
        assert 0 < len(eligible) < len(group)
        chosen = [row for row in group if row["preservation_representative"]]
        assert [row["unit_id"] for row in chosen] == [max(eligible, key=lambda row: row["ua"])["unit_id"]]
        assert sum(row["max_ua_diagnostic"] for row in group) == 1
        assert all(row["preservation_eligible"] == (row in eligible) for row in group)
    assert all(row["targeted_minus_mismatched_ua"] == row["ua"] - row["mismatched_ua"] for row in configurations)


def test_evaluable_styles_need_every_model_and_split_above_threshold() -> None:
    rows = [
        {"model": "sana", "class_name": "Mosaic", "validation_accuracy": 0.9, "external_accuracy": 0.8},
        {"model": "nitro", "class_name": "Mosaic", "validation_accuracy": 0.85, "external_accuracy": 1.0},
        {"model": "sana", "class_name": "Cubism", "validation_accuracy": 0.95, "external_accuracy": 0.95},
        {"model": "nitro", "class_name": "Cubism", "validation_accuracy": 0.79, "external_accuracy": 1.0},
        {"model": "sana", "class_name": "Seed_Images", "validation_accuracy": 1.0, "external_accuracy": 1.0},
    ]

    assert aggregate.select_evaluable_styles(rows) == ("Mosaic",)


def _predictions(unit: runner.Unit) -> list[dict[str, Any]]:
    config = load_config(CONFIGS / "common10.yaml")
    items = runner.evaluation_items(config, unit.family)
    rows = []
    for index, style in enumerate(aggregate.COMMON_STYLES):
        for seed in SEEDS:
            for item in items:
                wrong = (index + seed + len(item.prompt_id)) % 3 == 0
                rows.append(
                    {
                        "model": unit.family,
                        "unit_id": unit.unit_id,
                        "target_style": style,
                        "condition": "targeted",
                        "prompt_id": item.prompt_id,
                        "seed": seed,
                        "kind": item.kind,
                        "expected_style": item.style,
                        "expected_object": item.object_name,
                        "style_prediction": "Sketch" if wrong else item.style,
                        "object_prediction": "Sea" if wrong else item.object_name,
                    }
                )
    return rows


def test_cluster_intervals_bracket_the_mean_and_are_seeded() -> None:
    unit = _units()[0]
    predictions = _predictions(unit)
    clusters = []
    for style in aggregate.COMMON_STYLES:
        for seed in SEEDS:
            group = [row for row in predictions if row["target_style"] == style and row["seed"] == seed]
            target = [row for row in group if row["expected_style"] == style]
            clusters.append(1.0 - np.mean([row["style_prediction"] == row["expected_style"] for row in target]))
    retained = [row for row in predictions if row["kind"] == "styled" and row["expected_style"] != row["target_style"]]
    plain = [row for row in predictions if row["kind"] == "plain"]
    per_sae = [
        {
            "model": unit.family,
            "unit_id": unit.unit_id,
            "ua": float(np.mean(clusters)),
            "ira": float(np.mean([row["style_prediction"] == row["expected_style"] for row in retained])),
            "cra": float(np.mean([row["object_prediction"] == row["expected_object"] for row in plain])),
        }
    ]

    first = aggregate.add_cluster_intervals(per_sae, predictions, draws=500)
    second = aggregate.add_cluster_intervals(per_sae, predictions, draws=500)

    assert first == second
    for metric in ("ua", "ira", "cra"):
        assert first[0][f"{metric}_ci_low"] <= first[0][metric] <= first[0][f"{metric}_ci_high"]
    with pytest.raises(ValueError, match="aggregate mismatch"):
        aggregate.add_cluster_intervals([{**per_sae[0], "ua": 2.0}], predictions, draws=10)
