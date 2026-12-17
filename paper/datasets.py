"""Typed readers for the derived result tables in ``paper/data/``.

Every renderer reads its inputs through this module, and this module reads
only from ``paper/data/``. Provenance of each file is recorded in
``paper/data/README.md``.
"""

from __future__ import annotations

import csv
import json
import statistics
from collections import defaultdict
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

DATA_DIR = Path(__file__).resolve().parent / "data"

# Canonical keys used throughout the renderers.
MODELS = ("sana", "nitro")
MODEL_LABELS = {"sana": "SANA-Sprint", "nitro": "Nitro-1-PixArt"}
ENVIRONMENTS = ("sana_student_default", "nitro_student_default", "sana_teacher_default")
FAMILIES = ("vanilla_l1", "topk", "jumprelu")
INPUTS = ("none", "mean_center_mean", "mean_center_geometric_median", "layernorm_sqrt_d", "rms")
LAYERS = (2, 8, 14, 20, 26)
REFERENCE_METHODS = ("no_intervention", "prompt_rewrite", "dense")
RETRIEVALS = ("direct", "contrastive")
DIFFICULTIES = ("under-specified", "explicit-conflict")
TOPICS = ("color", "appearance", "texture", "material", "state")

_MODEL_BY_LABEL = {"SANA-Sprint": "sana", "Nitro-1-PixArt": "nitro"}
_FAMILY_BY_LABEL = {"Vanilla L1": "vanilla_l1", "TopK": "topk", "JumpReLU": "jumprelu"}
_INPUT_BY_LABEL = {
    "None": "none",
    "Mean center": "mean_center_mean",
    "Geo-median center": "mean_center_geometric_median",
    "LayerNorm sqrt(d)": "layernorm_sqrt_d",
    "RMS": "rms",
}


def read_csv(name: str) -> list[dict[str, str]]:
    """Rows of ``paper/data/<name>`` as string dictionaries."""
    with (DATA_DIR / name).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def read_json(name: str) -> Any:
    """Parsed ``paper/data/<name>``."""
    return json.loads((DATA_DIR / name).read_text(encoding="utf-8"))


def _optional(value: str) -> float | None:
    return float(value) if value.strip() else None


# ---------------------------------------------------------------------------
# Steering benchmark (Tab. 1, Fig. 4, Fig. 7)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SteeringSeed:
    """One method's case-averaged metrics for one generation seed and benchmark stratum."""

    environment: str
    method_group: str
    family: str
    normalization: str
    retrieval: str
    difficulty: str
    topic: str
    seed: int
    region_delta: float
    lpips_out: float


@dataclass(frozen=True)
class SeedSummary:
    """Mean and sample SD (``ddof=1``) over generation seeds."""

    region_delta_mean: float
    region_delta_sd: float
    lpips_out_mean: float
    lpips_out_sd: float
    seeds: int


# environment, family, normalization, retrieval
MethodKey = tuple[str, str, str, str]


@cache
def steering_seeds() -> tuple[SteeringSeed, ...]:
    """All 5,346 per-seed rows: 3 environments x 33 methods x 18 strata x 3 seeds."""
    rows = [
        SteeringSeed(
            environment=row["environment"],
            method_group=row["method_group"],
            family=row["family"],
            normalization=row["normalization"],
            retrieval=row["retrieval"],
            difficulty=row["difficulty_group"],
            topic=row["topic_group"],
            seed=int(row["seed"]),
            region_delta=float(row["region_delta"]),
            lpips_out=float(row["lpips_out"]),
        )
        for row in read_csv("steering_per_seed_metrics.csv")
    ]
    if len(rows) != 5346:
        raise ValueError(f"expected 5,346 per-seed steering rows, found {len(rows)}")
    return tuple(rows)


def summarize(rows: list[SteeringSeed]) -> SeedSummary:
    """Equal-weight mean and sample SD over the seed-level case means."""
    seeds = sorted(row.seed for row in rows)
    if seeds != [0, 1, 2]:
        raise ValueError(f"expected generation seeds 0, 1, 2; found {seeds}")
    deltas = [row.region_delta for row in rows]
    lpips = [row.lpips_out for row in rows]
    return SeedSummary(
        region_delta_mean=statistics.fmean(deltas),
        region_delta_sd=statistics.stdev(deltas),
        lpips_out_mean=statistics.fmean(lpips),
        lpips_out_sd=statistics.stdev(lpips),
        seeds=len(rows),
    )


@cache
def steering_summary(difficulty: str = "all", topic: str = "all") -> dict[MethodKey, SeedSummary]:
    """Seed summaries of every environment and method in one benchmark stratum."""
    groups: dict[MethodKey, list[SteeringSeed]] = defaultdict(list)
    for row in steering_seeds():
        if row.difficulty == difficulty and row.topic == topic:
            groups[(row.environment, row.family, row.normalization, row.retrieval)].append(row)
    if len(groups) != len(ENVIRONMENTS) * 33:
        raise ValueError(f"expected 99 methods in stratum {difficulty}/{topic}, found {len(groups)}")
    return {key: summarize(rows) for key, rows in groups.items()}


# ---------------------------------------------------------------------------
# SAE dictionaries (Fig. 3, Figs. 5-6, Tabs. 4-5)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DictionaryUnit:
    """Evaluation of one of the 150 SAE dictionaries (validation-selected checkpoint)."""

    unit_id: str
    model: str
    layer: int
    family: str
    normalization: str
    ev_input: float
    ev_raw: float | None
    l0: float
    utilization: float
    coverage: float
    dino: float | None
    siglip: float | None


@cache
def dictionary_units() -> tuple[DictionaryUnit, ...]:
    """The 150 dictionaries: 2 generators x 5 layers x 3 families x 5 input settings."""
    units = []
    for row in read_csv("dictionary_metrics.csv"):
        unit = DictionaryUnit(
            unit_id=row["unit_id"],
            model=_MODEL_BY_LABEL[row["model"]],
            layer=int(row["layer"]),
            family=_FAMILY_BY_LABEL[row["sae_family"]],
            normalization=_INPUT_BY_LABEL[row["normalization"]],
            ev_input=float(row["eval_ev_model"]),
            ev_raw=_optional(row["eval_ev_raw"]),
            l0=float(row["eval_l0"]),
            utilization=float(row["train_active_fraction"]),
            coverage=float(row["evidence_coverage"]),
            dino=_optional(row["dino_mean"]),
            siglip=_optional(row["siglip_mean"]),
        )
        if not unit.unit_id.endswith(f"__{unit.normalization}__{unit.family}"):
            raise ValueError(f"unit {unit.unit_id} does not match its configuration columns")
        units.append(unit)
    if len({unit.unit_id for unit in units}) != 150:
        raise ValueError("expected 150 distinct dictionaries")
    return tuple(units)


def dictionary_unit(model: str, layer: int, family: str, normalization: str) -> DictionaryUnit:
    """The dictionary with the given configuration."""
    for unit in dictionary_units():
        if (unit.model, unit.layer, unit.family, unit.normalization) == (model, layer, family, normalization):
            return unit
    raise KeyError((model, layer, family, normalization))


# ---------------------------------------------------------------------------
# Visual index (Tab. 7)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class IndexSize:
    """Feature-catalog size of one layer-14 dictionary."""

    model: str
    family: str
    normalization: str
    dictionary_features: int
    features_with_evidence: int
    indexed_features: int


@cache
def visual_index_sizes() -> tuple[IndexSize, ...]:
    """The 30 layer-14 feature catalogs."""
    sizes = tuple(
        IndexSize(
            model=row["generator"],
            family=row["sae_family"],
            normalization=row["input"],
            dictionary_features=int(row["dictionary_features"]),
            features_with_evidence=int(row["features_with_evidence"]),
            indexed_features=int(row["indexed_features"]),
        )
        for row in read_csv("visual_index_sizes.csv")
    )
    if len(sizes) != 30:
        raise ValueError(f"expected 30 layer-14 catalogs, found {len(sizes)}")
    return sizes


# ---------------------------------------------------------------------------
# Style suppression (Fig. 8a, Fig. 9, Tabs. 10-11, 13-14)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StyleUnit:
    """Style-suppression result of one layer-14 dictionary, averaged over the ten target styles."""

    model: str
    family: str
    normalization: str
    ua: float
    ira: float
    cra: float
    ua_ci: tuple[float, float]
    ira_ci: tuple[float, float]
    cra_ci: tuple[float, float]


@dataclass(frozen=True)
class StyleTarget:
    """Style-suppression result of one dictionary for one target style."""

    model: str
    family: str
    normalization: str
    style: str
    ua: float
    ira: float
    cra: float
    mismatched_ua: float
    baseline_accuracy: float


@cache
def style_units() -> tuple[StyleUnit, ...]:
    """The 30 layer-14 dictionaries (15 per generator)."""
    units = tuple(
        StyleUnit(
            model=row["model"],
            family=row["sae_family"],
            normalization=row["normalization"],
            ua=float(row["ua"]),
            ira=float(row["ira"]),
            cra=float(row["cra"]),
            ua_ci=(float(row["ua_ci_low"]), float(row["ua_ci_high"])),
            ira_ci=(float(row["ira_ci_low"]), float(row["ira_ci_high"])),
            cra_ci=(float(row["cra_ci_low"]), float(row["cra_ci_high"])),
        )
        for row in read_csv("style_unit_metrics.csv")
    )
    if len(units) != 30:
        raise ValueError(f"expected 30 style-suppression dictionaries, found {len(units)}")
    return units


@cache
def style_targets() -> tuple[StyleTarget, ...]:
    """Per-target-style results: 30 dictionaries x 10 styles."""
    targets = tuple(
        StyleTarget(
            model=row["model"],
            family=row["sae_family"],
            normalization=row["normalization"],
            style=row["target_style"],
            ua=float(row["ua"]),
            ira=float(row["ira"]),
            cra=float(row["cra"]),
            mismatched_ua=float(row["mismatched_ua"]),
            baseline_accuracy=float(row["baseline_target_accuracy"]),
        )
        for row in read_csv("style_per_style_metrics.csv")
        if row["condition"] == "targeted"
    )
    if len(targets) != 300:
        raise ValueError(f"expected 300 per-style rows, found {len(targets)}")
    return targets


def style_unit(model: str, family: str, normalization: str) -> StyleUnit:
    """The style-suppression result of the given dictionary."""
    for unit in style_units():
        if (unit.model, unit.family, unit.normalization) == (model, family, normalization):
            return unit
    raise KeyError((model, family, normalization))


def style_control_ua(model: str, family: str, normalization: str) -> float:
    """Mismatched-feature UA of a dictionary, averaged over the ten target styles."""
    values = [
        target.mismatched_ua
        for target in style_targets()
        if (target.model, target.family, target.normalization) == (model, family, normalization)
    ]
    if len(values) != 10:
        raise ValueError(f"expected ten target styles for {(model, family, normalization)}")
    return statistics.fmean(values)


def style_selection(model: str, threshold: float = 0.9) -> StyleUnit:
    """Highest-UA dictionary whose mean IRA and CRA are both at least ``threshold``."""
    eligible = [
        unit for unit in style_units() if unit.model == model and unit.ira >= threshold and unit.cra >= threshold
    ]
    return max(eligible, key=lambda unit: unit.ua)


@dataclass(frozen=True)
class StyleEvaluator:
    """Accuracy of a generator-specific style evaluator (fractions)."""

    model: str
    validation_top1: float
    validation_top5: float
    external_top1: float
    external_top5: float
    released_external_top1: float
    other_external_top1: float


@cache
def style_evaluators() -> dict[str, StyleEvaluator]:
    """Evaluator accuracies keyed by generator."""
    return {
        row["model"]: StyleEvaluator(
            model=row["model"],
            validation_top1=float(row["validation_top1"]),
            validation_top5=float(row["validation_top5"]),
            external_top1=float(row["external_top1"]),
            external_top5=float(row["external_top5"]),
            released_external_top1=float(row["released_classifier_external_top1"]),
            other_external_top1=float(row["other_model_classifier_external_top1"]),
        )
        for row in read_csv("style_evaluator_summary.csv")
    }


@cache
def style_class_accuracy() -> dict[tuple[str, str], tuple[float, float]]:
    """Per-class (validation, external) accuracy of the matched evaluator, keyed by (model, class)."""
    return {
        (row["model"], row["class_name"]): (float(row["validation_accuracy"]), float(row["external_accuracy"]))
        for row in read_csv("style_evaluator_per_class.csv")
    }


@cache
def style_representatives() -> dict[str, dict[str, str]]:
    """The preservation-qualified representative dictionary of each generator (Fig. 8a)."""
    rows = [row for row in read_csv("style_representatives.csv") if row["preservation_representative"] == "True"]
    selected = {row["model"]: row for row in rows}
    if set(selected) != set(MODELS) or len(rows) != len(MODELS):
        raise ValueError("expected one preservation-qualified representative per generator")
    return selected


# ---------------------------------------------------------------------------
# Nudity readout (Tab. 15, Fig. 13b): aggregates printed in the paper only
# ---------------------------------------------------------------------------


@cache
def readout_aggregates() -> dict[str, Any]:
    """Annotation counts and pooling-sensitivity results of the readout study."""
    data: dict[str, Any] = read_json("readout_aggregates.json")
    return data
