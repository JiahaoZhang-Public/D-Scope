"""The paper's style-suppression tables (App. F, Tabs. 10, 11, 13, 14) from the committed derived tables.

Reads the ``style_suppression_*`` tables of ``paper/data/`` (see its README) and recomputes, with
``dscope.applications.suppression.aggregate``:

- Tab. 10: validation top-1 and matched / released external top-1 from the
  per-class accuracies (both evaluation sets are class-balanced); validation
  top-5, external top-5 and other-generator top-1 as recorded;
- Tab. 11: the ten retained styles (at least 80% per-class accuracy on
  validation and external images for both generators) and their accuracies;
- Tab. 13: per-SAE UA, IRA, CRA and control UA, and the bold rows
  (preservation-first selection);
- Tab. 14: per-style UA, IRA, CRA and control UA of the two selected SAEs;
- the headline numbers of Sec. 6 (53.8% / 44.0% UA, 3.5% / 1.2% control UA).

Values are compared as the paper prints them (percentages to one decimal).
Expected values are transcribed from the paper's ``main.tex``.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from dscope.applications.suppression import aggregate

pytestmark = pytest.mark.repro

DATA = Path(__file__).resolve().parents[2] / "paper" / "data"
FAMILIES = {"L1": "vanilla_l1", "TopK": "topk", "JumpReLU": "jumprelu"}
INPUTS = {
    "None": "none",
    "Mean": "mean_center_mean",
    "Geo. median": "mean_center_geometric_median",
    "LayerNorm": "layernorm_sqrt_d",
    "RMS": "rms",
}
MODELS = {"SANA-Sprint": "sana", "Nitro-1-PixArt": "nitro"}

# Tab. 10: Val. top-1, Val. top-5, External top-1 (released, other, matched), External top-5.
TABLE_10 = {
    "SANA-Sprint": ("60.2", "83.3", "9.9", "51.1", "77.5", "95.1"),
    "Nitro-1-PixArt": ("51.7", "74.8", "9.5", "52.6", "66.7", "88.4"),
}

# Tab. 11: SANA Val., Ext., Base., then Nitro Val., Ext., Base.
TABLE_11 = {
    "Blossom_Season": ("87.5", "91.7", "90.0", "85.0", "87.5", "90.0"),
    "Comic_Etch": ("85.0", "100.0", "90.0", "92.5", "100.0", "100.0"),
    "Mosaic": ("90.0", "91.7", "92.5", "82.5", "100.0", "100.0"),
    "Neon_Lines": ("95.0", "100.0", "100.0", "95.0", "100.0", "100.0"),
    "Pencil_Drawing": ("90.0", "100.0", "100.0", "97.5", "100.0", "100.0"),
    "Pop_Art": ("80.0", "95.8", "97.5", "85.0", "95.8", "97.5"),
    "Red_Blue_Ink": ("97.5", "100.0", "100.0", "87.5", "100.0", "100.0"),
    "Ukiyoe": ("85.0", "100.0", "95.0", "92.5", "100.0", "100.0"),
    "Van_Gogh": ("87.5", "100.0", "100.0", "82.5", "100.0", "100.0"),
    "Watercolor": ("92.5", "100.0", "100.0", "95.0", "95.8", "100.0"),
}

# Tab. 13: (model, SAE family, input convention) -> UA, IRA, CRA, control UA; bold rows marked.
TABLE_13 = {
    ("SANA-Sprint", "L1", "None"): ("89.0", "52.6", "57.8", "49.5"),
    ("SANA-Sprint", "L1", "Mean"): ("38.0", "96.6", "92.5", "3.5"),
    ("SANA-Sprint", "L1", "Geo. median"): ("37.8", "96.5", "92.5", "3.5"),
    ("SANA-Sprint", "L1", "LayerNorm"): ("70.0", "71.1", "80.7", "26.7"),
    ("SANA-Sprint", "L1", "RMS"): ("29.0", "85.2", "93.0", "15.7"),
    ("SANA-Sprint", "TopK", "None"): ("53.8", "96.4", "92.5", "3.5"),
    ("SANA-Sprint", "TopK", "Mean"): ("68.0", "83.6", "85.8", "15.0"),
    ("SANA-Sprint", "TopK", "Geo. median"): ("71.0", "83.6", "86.0", "14.5"),
    ("SANA-Sprint", "TopK", "LayerNorm"): ("73.5", "79.5", "76.2", "22.5"),
    ("SANA-Sprint", "TopK", "RMS"): ("19.5", "96.5", "92.5", "3.5"),
    ("SANA-Sprint", "JumpReLU", "None"): ("74.8", "85.2", "83.5", "13.5"),
    ("SANA-Sprint", "JumpReLU", "Mean"): ("75.5", "80.6", "82.8", "17.2"),
    ("SANA-Sprint", "JumpReLU", "Geo. median"): ("79.2", "81.4", "83.0", "19.0"),
    ("SANA-Sprint", "JumpReLU", "LayerNorm"): ("89.2", "78.7", "84.2", "21.5"),
    ("SANA-Sprint", "JumpReLU", "RMS"): ("24.0", "95.8", "92.5", "3.2"),
    ("Nitro-1-PixArt", "L1", "None"): ("19.5", "90.3", "88.0", "11.2"),
    ("Nitro-1-PixArt", "L1", "Mean"): ("6.2", "98.6", "97.0", "1.5"),
    ("Nitro-1-PixArt", "L1", "Geo. median"): ("4.0", "98.5", "97.2", "1.5"),
    ("Nitro-1-PixArt", "L1", "LayerNorm"): ("48.3", "82.0", "88.2", "11.5"),
    ("Nitro-1-PixArt", "L1", "RMS"): ("14.8", "92.9", "90.0", "11.5"),
    ("Nitro-1-PixArt", "TopK", "None"): ("40.2", "89.4", "86.8", "10.2"),
    ("Nitro-1-PixArt", "TopK", "Mean"): ("36.0", "87.3", "89.5", "11.7"),
    ("Nitro-1-PixArt", "TopK", "Geo. median"): ("20.5", "94.9", "96.5", "2.7"),
    ("Nitro-1-PixArt", "TopK", "LayerNorm"): ("73.5", "70.9", "78.5", "23.5"),
    ("Nitro-1-PixArt", "TopK", "RMS"): ("14.5", "98.6", "97.0", "1.2"),
    ("Nitro-1-PixArt", "JumpReLU", "None"): ("41.5", "96.6", "96.2", "1.7"),
    ("Nitro-1-PixArt", "JumpReLU", "Mean"): ("44.0", "94.9", "97.0", "1.2"),
    ("Nitro-1-PixArt", "JumpReLU", "Geo. median"): ("36.2", "97.7", "97.0", "1.2"),
    ("Nitro-1-PixArt", "JumpReLU", "LayerNorm"): ("86.0", "50.8", "73.5", "50.7"),
    ("Nitro-1-PixArt", "JumpReLU", "RMS"): ("22.7", "88.9", "88.0", "6.0"),
}
BOLD_ROWS = {("SANA-Sprint", "TopK", "None"), ("Nitro-1-PixArt", "JumpReLU", "Mean")}

# Cells where the paper's rounding differs from ``f"{100 * value:.1f}"``: the exact
# value and the printed one. 203 of 400 control images are misclassified (50.75%).
KNOWN_ROUNDING = {("Nitro-1-PixArt", "JumpReLU", "LayerNorm", "control UA"): (0.5075, "50.7")}

# Tab. 14: SANA UA, IRA, CRA, control, then Nitro UA, IRA, CRA, control.
TABLE_14 = {
    "Blossom_Season": ("70.0", "96.9", "92.5", "10.0", "10.0", "99.7", "97.5", "10.0"),
    "Comic_Etch": ("12.5", "97.2", "92.5", "10.0", "22.5", "98.6", "97.5", "0.0"),
    "Mosaic": ("100.0", "96.9", "92.5", "7.5", "32.5", "95.8", "97.5", "0.0"),
    "Neon_Lines": ("2.5", "95.0", "92.5", "0.0", "90.0", "96.1", "97.5", "0.0"),
    "Pencil_Drawing": ("100.0", "96.4", "92.5", "0.0", "87.5", "77.8", "100.0", "0.0"),
    "Pop_Art": ("5.0", "96.4", "92.5", "2.5", "92.5", "92.8", "95.0", "2.5"),
    "Red_Blue_Ink": ("5.0", "96.1", "92.5", "0.0", "0.0", "98.6", "95.0", "0.0"),
    "Ukiyoe": ("75.0", "96.7", "92.5", "5.0", "2.5", "98.6", "97.5", "0.0"),
    "Van_Gogh": ("100.0", "96.1", "92.5", "0.0", "52.5", "91.9", "95.0", "0.0"),
    "Watercolor": ("67.5", "96.1", "92.5", "0.0", "50.0", "98.6", "97.5", "0.0"),
}
SELECTED = {
    "sana": "sana_sprint_0.6b__layer_14__none__topk",
    "nitro": "nitro_1_pixart_0.6b__layer_14__mean_center_mean__jumprelu",
}


def _percent(value: float) -> str:
    return f"{100 * value:.1f}"


def _rows(name: str) -> list[dict[str, str]]:
    with (DATA / name).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _gates() -> dict[str, Any]:
    return {
        model: json.loads((DATA / f"style_suppression_baseline_gate_{model}.json").read_text(encoding="utf-8"))
        for model in SELECTED
    }


@pytest.fixture(scope="module")
def per_style() -> list[dict[str, Any]]:
    summary = aggregate.read_summary([DATA / "style_suppression_summary.csv"])
    aggregate.validate_summary(summary)
    return aggregate.build_per_style(summary, _gates())


@pytest.fixture(scope="module")
def configurations(per_style: list[dict[str, Any]]) -> dict[tuple[str, str, str], dict[str, Any]]:
    rows = aggregate.build_configurations(per_style)
    return {(row["model"], row["sae_family"], row["normalization"]): row for row in rows}


def test_table_10_evaluator_accuracy() -> None:
    classes = _rows("style_suppression_evaluator_classes.csv")
    summary = {row["model"]: row for row in _rows("style_suppression_evaluator_summary.csv")}
    for label, model in MODELS.items():
        per_class = [row for row in classes if row["model"] == model]
        assert len(per_class) == 51
        record = summary[model]
        recomputed = {
            column: float(np.mean([float(row[column]) for row in per_class]))
            for column in ("validation_accuracy", "external_accuracy", "released_classifier_external_accuracy")
        }
        assert recomputed["validation_accuracy"] == pytest.approx(float(record["validation_top1"]), abs=1e-12)
        assert recomputed["external_accuracy"] == pytest.approx(float(record["external_top1"]), abs=1e-12)
        assert recomputed["released_classifier_external_accuracy"] == pytest.approx(
            float(record["released_classifier_external_top1"]), abs=1e-12
        )
        actual = (
            _percent(recomputed["validation_accuracy"]),
            _percent(float(record["validation_top5"])),
            _percent(recomputed["released_classifier_external_accuracy"]),
            _percent(float(record["other_model_classifier_external_top1"])),
            _percent(recomputed["external_accuracy"]),
            _percent(float(record["external_top5"])),
        )
        assert actual == TABLE_10[label], label


def test_table_11_retained_styles() -> None:
    classes = _rows("style_suppression_evaluator_classes.csv")
    gates = _gates()

    assert aggregate.select_evaluable_styles(classes) == aggregate.COMMON_STYLES == tuple(TABLE_11)
    for style, expected in TABLE_11.items():
        actual: list[str] = []
        for model in ("sana", "nitro"):
            row = next(value for value in classes if value["model"] == model and value["class_name"] == style)
            actual += [
                _percent(float(row["validation_accuracy"])),
                _percent(float(row["external_accuracy"])),
                _percent(gates[model]["per_style_accuracy"][style]),
            ]
        assert tuple(actual) == expected, style
    assert all(min(gate["per_style_accuracy"].values()) >= 0.9 for gate in gates.values())


def test_table_13_complete_results(configurations: dict[tuple[str, str, str], dict[str, Any]]) -> None:
    assert len(configurations) == len(TABLE_13) == 30
    mismatches = []
    for (label, family, convention), expected in TABLE_13.items():
        row = configurations[(MODELS[label], FAMILIES[family], INPUTS[convention])]
        for metric, column, printed in zip(
            ("UA", "IRA", "CRA", "control UA"), ("ua", "ira", "cra", "mismatched_ua"), expected, strict=True
        ):
            known = KNOWN_ROUNDING.get((label, family, convention, metric))
            if known is not None:
                exact, paper = known
                assert printed == paper
                assert row[column] == pytest.approx(exact, abs=1e-12)
                continue
            if _percent(row[column]) != printed:
                mismatches.append((label, family, convention, metric, _percent(row[column]), printed))
        assert row["preservation_representative"] == ((label, family, convention) in BOLD_ROWS)
    assert mismatches == []


def test_table_14_per_style_results(per_style: list[dict[str, Any]]) -> None:
    for style, expected in TABLE_14.items():
        actual: list[str] = []
        for model in ("sana", "nitro"):
            row = next(
                value for value in per_style if value["unit_id"] == SELECTED[model] and value["target_style"] == style
            )
            actual += [_percent(row[column]) for column in ("ua", "ira", "cra", "mismatched_ua")]
        assert tuple(actual) == expected, style


def test_headline_numbers(configurations: dict[tuple[str, str, str], dict[str, Any]]) -> None:
    selected = {row["model"]: row for row in configurations.values() if row["preservation_representative"]}

    assert {model: row["unit_id"] for model, row in selected.items()} == SELECTED
    assert (_percent(selected["sana"]["ua"]), _percent(selected["nitro"]["ua"])) == ("53.8", "44.0")
    assert (_percent(selected["sana"]["mismatched_ua"]), _percent(selected["nitro"]["mismatched_ua"])) == ("3.5", "1.2")


def test_recorded_intervals_bracket_the_recomputed_means(per_style: list[dict[str, Any]]) -> None:
    """The committed 95% intervals (Fig. 9) belong to the recomputed per-SAE means."""
    per_sae = {row["unit_id"]: row for row in aggregate.build_per_sae(per_style)}
    intervals = _rows("style_suppression_intervals.csv")

    assert {row["unit_id"] for row in intervals} == set(per_sae)
    for row in intervals:
        for metric in ("ua", "ira", "cra"):
            assert float(row[f"{metric}_ci_low"]) <= per_sae[row["unit_id"]][metric] <= float(row[f"{metric}_ci_high"])
