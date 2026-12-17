"""Paper tables of the style-suppression study (paper App. F, Tabs. 10, 11, 13 and 14; Fig. 9).

Aggregates the outputs of ``dscope suppress evaluate`` (``summary.csv`` and,
for intervals, ``predictions.csv``, merged over all target-style shards) and
the two baseline gates:

- :func:`build_per_style`: one row per model, SAE and target style with the
  targeted metrics, the paired mismatched-control metrics and the baseline
  recognition (Tab. 14).
- :func:`build_per_sae`: per-SAE means (and sample SDs) over the ten target
  styles (Tab. 13, Fig. 9).
- :func:`add_cluster_intervals`: 95% percentile intervals of the targeted
  UA, IRA and CRA from 10,000 bootstrap resamples of the 50 target-style x
  seed clusters of each SAE (Fig. 9 error bars; needs ``predictions.csv``).
- :func:`build_configurations`: per-SAE means including the control UA, and
  the preservation-first selection (maximum mean UA among the SAEs with mean
  IRA and CRA of at least 90%) of each model (Tab. 13, bold rows).
- :func:`select_evaluable_styles`: the styles recognized with at least 80%
  per-class accuracy on validation and external images by both evaluators
  (Tab. 11).

Means are taken in target-style order, as in the aggregation that produced
the paper's tables.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from dscope.applications.suppression._io import read_csv, write_csv
from dscope.applications.suppression.prompts import UNLEARNCANVAS_STYLES

__all__ = [
    "BOOTSTRAP_DRAWS",
    "BOOTSTRAP_SEED",
    "COMMON_STYLES",
    "NORMALIZATIONS",
    "SAE_FAMILIES",
    "add_cluster_intervals",
    "aggregate_run",
    "build_configurations",
    "build_per_sae",
    "build_per_style",
    "parse_unit",
    "read_predictions",
    "read_summary",
    "select_evaluable_styles",
    "validate_predictions",
    "validate_summary",
]

# The ten target styles of the paper, in configuration order.
COMMON_STYLES = (
    "Blossom_Season",
    "Comic_Etch",
    "Mosaic",
    "Neon_Lines",
    "Pencil_Drawing",
    "Pop_Art",
    "Red_Blue_Ink",
    "Ukiyoe",
    "Van_Gogh",
    "Watercolor",
)
NORMALIZATIONS = (
    "none",
    "mean_center_mean",
    "mean_center_geometric_median",
    "layernorm_sqrt_d",
    "rms",
)
SAE_FAMILIES = ("vanilla_l1", "topk", "jumprelu")
BOOTSTRAP_SEED = 30210
BOOTSTRAP_DRAWS = 10_000
SUMMARY_KEY = ("model", "unit_id", "target_style", "condition")
EXPECTED_SUMMARY_ROWS = 600
EXPECTED_PREDICTION_ROWS = 264_000
PREDICTIONS_PER_CONDITION = 440
# Target-style, retained-style and plain-object images per target style and condition.
EXPECTED_SUPPORT = (40, 360, 40)
EXPECTED_CLUSTERS = 50
SUMMARY_FLOATS = ("ua", "ira", "cra", "target_probability_drop")
SUMMARY_INTS = ("target_examples", "retention_examples", "plain_examples")
MISMATCH_COLUMNS = {
    "ua": "mismatched_ua",
    "ira": "mismatched_ira",
    "cra": "mismatched_cra",
    "target_probability_drop": "mismatched_target_probability_drop",
}
CONFIGURATION_METRICS = (
    "ua",
    "ira",
    "cra",
    "mismatched_ua",
    "mismatched_ira",
    "mismatched_cra",
    "baseline_target_accuracy",
    "baseline_plain_object_accuracy",
)


def parse_unit(unit_id: str) -> tuple[str, str]:
    """``(normalization, sae_family)`` of a layer-14 unit ID."""
    suffix = unit_id.split("__layer_14__", maxsplit=1)[1]
    for normalization in sorted(NORMALIZATIONS, key=len, reverse=True):
        marker = f"{normalization}__"
        if suffix.startswith(marker):
            return normalization, suffix.removeprefix(marker)
    raise ValueError(f"cannot parse unit id: {unit_id}")


def _mean(values: Sequence[float]) -> float:
    return float(np.mean(np.asarray(values, dtype=np.float64)))


def _std(values: Sequence[float]) -> float:
    return float(np.std(np.asarray(values, dtype=np.float64), ddof=1))


# ---------------------------------------------------------------------------
# Inputs.
# ---------------------------------------------------------------------------


def read_summary(paths: Iterable[str | Path]) -> list[dict[str, Any]]:
    """Rows of one or more ``summary.csv`` files with numeric columns parsed."""
    rows: list[dict[str, Any]] = []
    for path in paths:
        for raw in read_csv(path):
            row: dict[str, Any] = dict(raw)
            row.update({key: float(raw[key]) for key in SUMMARY_FLOATS})
            row.update({key: int(raw[key]) for key in SUMMARY_INTS})
            rows.append(row)
    return rows


def read_predictions(paths: Iterable[str | Path]) -> list[dict[str, Any]]:
    """Rows of one or more ``predictions.csv`` files (seed parsed; empty ``expected_style`` becomes None)."""
    rows: list[dict[str, Any]] = []
    for path in paths:
        for raw in read_csv(path):
            row: dict[str, Any] = dict(raw)
            row["seed"] = int(raw["seed"])
            row["expected_style"] = raw["expected_style"] or None
            rows.append(row)
    return rows


def validate_summary(summary: Sequence[Mapping[str, Any]]) -> None:
    """Require 600 unique model/SAE/target/condition rows with finite metrics."""
    keys = [tuple(row[key] for key in SUMMARY_KEY) for row in summary]
    if len(summary) != EXPECTED_SUMMARY_ROWS or len(set(keys)) != len(keys):
        raise ValueError(f"expected {EXPECTED_SUMMARY_ROWS} unique style-condition rows")
    for row in summary:
        if not all(math.isfinite(float(row[key])) for key in (*SUMMARY_FLOATS, *SUMMARY_INTS)):
            raise ValueError("summary contains a non-finite numeric value")


def validate_predictions(predictions: Sequence[Mapping[str, Any]]) -> None:
    """Require 264,000 unique predictions, 440 per SAE, target and condition, with 40/360/40 support."""
    keys = [(*(row[key] for key in SUMMARY_KEY), row["prompt_id"], row["seed"]) for row in predictions]
    if len(predictions) != EXPECTED_PREDICTION_ROWS or len(set(keys)) != len(keys):
        raise ValueError(f"expected {EXPECTED_PREDICTION_ROWS:,} unique prediction rows")
    groups: dict[tuple[Any, ...], list[Mapping[str, Any]]] = {}
    for row in predictions:
        groups.setdefault(tuple(row[key] for key in SUMMARY_KEY), []).append(row)
    for key, frame in sorted(groups.items()):
        if len(frame) != PREDICTIONS_PER_CONDITION:
            raise ValueError(f"every unit-target-condition must have {PREDICTIONS_PER_CONDITION} predictions")
        target_style = key[2]
        shape = (
            sum(row["expected_style"] == target_style for row in frame),
            sum(row["kind"] == "styled" and row["expected_style"] != target_style for row in frame),
            sum(row["kind"] == "plain" for row in frame),
        )
        if shape != EXPECTED_SUPPORT:
            raise ValueError(f"invalid UA/IRA/CRA support for {key}: {shape}")


# ---------------------------------------------------------------------------
# Tables.
# ---------------------------------------------------------------------------


def build_per_style(
    summary: Sequence[Mapping[str, Any]],
    gates: Mapping[str, Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Pair each targeted row with its mismatched control and the baseline gate (300 rows).

    Sorted by model, normalization, SAE family and target style.
    """
    mismatched: dict[tuple[str, str, str], Mapping[str, Any]] = {}
    for row in summary:
        if row["condition"] == "mismatched":
            key = (str(row["model"]), str(row["unit_id"]), str(row["target_style"]))
            if key in mismatched:
                raise ValueError(f"duplicate mismatched row: {key}")
            mismatched[key] = row
    rows: list[dict[str, Any]] = []
    for row in summary:
        if row["condition"] != "targeted":
            continue
        model, unit_id, style = str(row["model"]), str(row["unit_id"]), str(row["target_style"])
        control = mismatched.pop((model, unit_id, style), None)
        if control is None:
            raise ValueError(f"missing mismatched row for {(model, unit_id, style)}")
        merged: dict[str, Any] = dict(row)
        merged.update({column: control[metric] for metric, column in MISMATCH_COLUMNS.items()})
        merged["probability_specificity"] = (
            merged["target_probability_drop"] - merged["mismatched_target_probability_drop"]
        )
        merged["baseline_target_accuracy"] = float(gates[model]["per_style_accuracy"][style])
        merged["baseline_apparent_ua"] = 1.0 - merged["baseline_target_accuracy"]
        merged["ua_gain_over_baseline"] = merged["ua"] - merged["baseline_apparent_ua"]
        merged["baseline_plain_object_accuracy"] = float(gates[model]["plain_object_accuracy"])
        merged["normalization"], merged["sae_family"] = parse_unit(unit_id)
        rows.append(merged)
    if mismatched:
        raise ValueError(f"mismatched rows without a targeted row: {sorted(mismatched)[:3]}")
    if {row["target_style"] for row in rows} != set(COMMON_STYLES) or len(rows) != len(COMMON_STYLES) * 30:
        raise ValueError("per-style result does not cover the common ten styles")
    return sorted(rows, key=lambda row: (row["model"], row["normalization"], row["sae_family"], row["target_style"]))


def _by_unit(per_style: Sequence[Mapping[str, Any]]) -> dict[tuple[str, str], list[Mapping[str, Any]]]:
    groups: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
    for row in per_style:
        groups.setdefault((str(row["model"]), str(row["unit_id"])), []).append(row)
    return dict(sorted(groups.items()))


def build_per_sae(per_style: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Per-SAE means over the ten target styles (30 rows), sorted by model, normalization and SAE family."""
    rows = []
    for (model, unit_id), frame in _by_unit(per_style).items():
        if len(frame) != len(COMMON_STYLES):
            raise ValueError(f"{unit_id} does not have ten target styles")
        normalization, family = parse_unit(unit_id)
        rows.append(
            {
                "model": model,
                "unit_id": unit_id,
                "normalization": normalization,
                "sae_family": family,
                "ua": _mean([row["ua"] for row in frame]),
                "ua_std_across_styles": _std([row["ua"] for row in frame]),
                "ira": _mean([row["ira"] for row in frame]),
                "ira_std_across_styles": _std([row["ira"] for row in frame]),
                "cra": _mean([row["cra"] for row in frame]),
                "cra_std_across_styles": _std([row["cra"] for row in frame]),
                "target_probability_drop": _mean([row["target_probability_drop"] for row in frame]),
                "probability_specificity": _mean([row["probability_specificity"] for row in frame]),
                "baseline_target_accuracy": _mean([row["baseline_target_accuracy"] for row in frame]),
                "baseline_plain_object_accuracy": _mean([row["baseline_plain_object_accuracy"] for row in frame]),
            }
        )
    if len(rows) != 30:
        raise ValueError(f"expected 30 SAE rows, found {len(rows)}")
    return sorted(rows, key=lambda row: (row["model"], row["normalization"], row["sae_family"]))


def _accuracy(rows: Sequence[Mapping[str, Any]], prediction: str, expected: str) -> float:
    return _mean([float(row[prediction] == row[expected]) for row in rows])


def add_cluster_intervals(
    per_sae: Sequence[Mapping[str, Any]],
    predictions: Sequence[Mapping[str, Any]],
    *,
    seed: int = BOOTSTRAP_SEED,
    draws: int = BOOTSTRAP_DRAWS,
) -> list[dict[str, Any]]:
    """Add ``{ua,ira,cra}_ci_{low,high}``: 95% percentile intervals over bootstrap resamples of clusters.

    A cluster is one target style and seed of the targeted condition (50 per
    SAE). One generator seeded with ``seed`` serves all SAEs in (model, unit)
    order; clusters are ordered by target style, then seed.
    """
    result = [dict(row) for row in per_sae]
    index = {(str(row["model"]), str(row["unit_id"])): position for position, row in enumerate(result)}
    units: dict[tuple[str, str], dict[tuple[str, int], list[Mapping[str, Any]]]] = {}
    for row in predictions:
        if row["condition"] != "targeted":
            continue
        clusters = units.setdefault((str(row["model"]), str(row["unit_id"])), {})
        clusters.setdefault((str(row["target_style"]), int(row["seed"])), []).append(row)
    rng = np.random.default_rng(seed)
    for (model, unit_id), clusters in sorted(units.items()):
        values = []
        for (target_style, _seed), group in sorted(clusters.items()):
            target = [row for row in group if row["expected_style"] == target_style]
            retained = [row for row in group if row["kind"] == "styled" and row["expected_style"] != target_style]
            plain = [row for row in group if row["kind"] == "plain"]
            values.append(
                (
                    1.0 - _accuracy(target, "style_prediction", "expected_style"),
                    _accuracy(retained, "style_prediction", "expected_style"),
                    _accuracy(plain, "object_prediction", "expected_object"),
                )
            )
        matrix = np.asarray(values, dtype=np.float64)
        if matrix.shape != (EXPECTED_CLUSTERS, 3):
            raise ValueError(f"invalid bootstrap support for {model}/{unit_id}")
        samples = rng.integers(0, len(matrix), size=(draws, len(matrix)))
        bootstrap = matrix[samples].mean(axis=1)
        low, high = np.percentile(bootstrap, [2.5, 97.5], axis=0)
        row = result[index[(model, unit_id)]]
        for column, metric in enumerate(("ua", "ira", "cra")):
            if not np.isclose(matrix[:, column].mean(), row[metric]):
                raise ValueError(f"aggregate mismatch for {model}/{unit_id}/{metric}")
            row[f"{metric}_ci_low"] = float(low[column])
            row[f"{metric}_ci_high"] = float(high[column])
    return result


def build_configurations(
    per_style: Sequence[Mapping[str, Any]],
    *,
    minimum_retention: float = 0.9,
) -> list[dict[str, Any]]:
    """Per-SAE means including the control (mismatched) metrics, and the preservation-first selection.

    ``preservation_eligible`` marks mean IRA and CRA of at least
    ``minimum_retention``; ``preservation_representative`` the eligible SAE
    with the highest mean UA of each model (the bold rows of Tab. 13);
    ``max_ua_diagnostic`` the highest mean UA of each model. Ties go to the
    first SAE in (model, unit ID) order. Rows are sorted by model and unit ID.
    """
    rows = []
    for (model, unit_id), frame in _by_unit(per_style).items():
        normalization, family = parse_unit(unit_id)
        row: dict[str, Any] = {
            "model": model,
            "unit_id": unit_id,
            "normalization": normalization,
            "sae_family": family,
        }
        row.update({metric: _mean([value[metric] for value in frame]) for metric in CONFIGURATION_METRICS})
        row["targeted_minus_mismatched_ua"] = row["ua"] - row["mismatched_ua"]
        row["n_styles"] = len(frame)
        row["preservation_eligible"] = row["ira"] >= minimum_retention and row["cra"] >= minimum_retention
        row["preservation_representative"] = False
        row["max_ua_diagnostic"] = False
        rows.append(row)
    for model in sorted({str(row["model"]) for row in rows}):
        group = [row for row in rows if row["model"] == model]
        eligible = [row for row in group if row["preservation_eligible"]]
        if eligible:
            _first_max(eligible, "ua")["preservation_representative"] = True
        _first_max(group, "ua")["max_ua_diagnostic"] = True
    return rows


def _first_max(rows: Sequence[dict[str, Any]], key: str) -> dict[str, Any]:
    best = rows[0]
    for row in rows[1:]:
        if row[key] > best[key]:
            best = row
    return best


def select_evaluable_styles(
    class_rows: Iterable[Mapping[str, Any]],
    *,
    threshold: float = 0.8,
    columns: Sequence[str] = ("validation_accuracy", "external_accuracy"),
) -> tuple[str, ...]:
    """Styles whose per-class accuracy is at least ``threshold`` in every column for every model (Tab. 11).

    ``class_rows`` have ``model``, ``class_name`` and the accuracy ``columns``;
    ``Seed_Images`` is never selected. Returned in UnlearnCanvas style order.
    """
    minimum: dict[str, float] = {}
    for row in class_rows:
        name = str(row["class_name"])
        value = min(float(row[column]) for column in columns)
        minimum[name] = min(minimum.get(name, value), value)
    return tuple(style for style in UNLEARNCANVAS_STYLES if style in minimum and minimum[style] >= threshold)


# ---------------------------------------------------------------------------
# ``dscope suppress aggregate``.
# ---------------------------------------------------------------------------


def aggregate_run(
    summary_paths: Sequence[str | Path],
    gate_paths: Mapping[str, str | Path],
    *,
    output: str | Path,
    prediction_paths: Sequence[str | Path] = (),
) -> dict[str, Any]:
    """Aggregate evaluation outputs into the paper tables under ``output``.

    Writes ``per_style.csv``, ``per_sae.csv``, ``configurations.csv`` and
    ``metrics.json``. ``gate_paths`` maps each model to its ``baseline_gate.json``. With
    ``prediction_paths``, the predictions are validated and ``per_sae.csv``
    gains the bootstrap intervals. Returns the ``metrics.json`` payload.
    """
    gates = {model: json.loads(Path(path).read_text(encoding="utf-8")) for model, path in gate_paths.items()}
    summary = read_summary(summary_paths)
    validate_summary(summary)
    predictions = read_predictions(prediction_paths) if prediction_paths else []
    if predictions:
        validate_predictions(predictions)
    per_style = build_per_style(summary, gates)
    per_sae = build_per_sae(per_style)
    if predictions:
        per_sae = add_cluster_intervals(per_sae, predictions)
    configurations = build_configurations(per_style)
    output_dir = Path(output)
    write_csv(output_dir / "per_style.csv", per_style)
    write_csv(output_dir / "per_sae.csv", per_sae)
    write_csv(output_dir / "configurations.csv", configurations)
    payload = {
        "styles": list(COMMON_STYLES),
        "baseline_gates": gates,
        "prediction_rows": len(predictions),
        "style_condition_rows": len(summary),
        "sae_rows": len(per_sae),
        "selected": {
            str(row["model"]): str(row["unit_id"]) for row in configurations if row["preservation_representative"]
        },
        "units": per_sae,
    }
    (output_dir / "metrics.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload
