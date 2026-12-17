"""UnlearnCanvas metrics: UA, IRA, CRA and the object-sweep selection (paper App. F, "Evaluation").

UA is one minus the target concept's classification accuracy, IRA the mean
accuracy on the other concepts of the same kind, and CRA the mean accuracy on
the concepts of the other kind (objects for a style target).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from statistics import fmean
from typing import Literal

from dscope.applications.suppression.prompts import UNLEARNCANVAS_OBJECTS, UNLEARNCANVAS_STYLES

__all__ = [
    "ConceptKind",
    "ObjectSweepRow",
    "UnlearnCanvasMetricRow",
    "aggregate_unlearncanvas_metrics",
    "compute_object_sweep_metric_row",
    "compute_unlearncanvas_metric_row",
    "select_object_hyperparameters",
]

ConceptKind = Literal["style", "object"]


@dataclass(frozen=True)
class UnlearnCanvasMetricRow:
    """Per-forgotten-concept UnlearnCanvas UA, IRA, CRA, and optional FID."""

    target_concept: str
    concept_kind: ConceptKind
    ua: float
    ira: float
    cra: float
    fid: float | None = None

    def __post_init__(self) -> None:
        valid = UNLEARNCANVAS_STYLES if self.concept_kind == "style" else UNLEARNCANVAS_OBJECTS
        if self.target_concept not in valid:
            raise ValueError("target concept does not belong to the requested UnlearnCanvas task")
        for value in (self.ua, self.ira, self.cra, self.fid):
            if value is not None and not math.isfinite(value):
                raise ValueError("UnlearnCanvas metrics must be finite")


def compute_unlearncanvas_metric_row(
    *,
    target_concept: str,
    concept_kind: ConceptKind,
    concept_accuracy: Mapping[str, float],
    cross_domain_accuracy: Mapping[str, float],
    fid: float | None = None,
) -> UnlearnCanvasMetricRow:
    """Compute UA/IRA/CRA using the reference macro definitions."""
    concepts = UNLEARNCANVAS_STYLES if concept_kind == "style" else UNLEARNCANVAS_OBJECTS
    cross_concepts = UNLEARNCANVAS_OBJECTS if concept_kind == "style" else UNLEARNCANVAS_STYLES
    if set(concepts) - set(concept_accuracy) or set(cross_concepts) - set(cross_domain_accuracy):
        raise ValueError("accuracy mappings do not cover the official concept vocabularies")
    return UnlearnCanvasMetricRow(
        target_concept=target_concept,
        concept_kind=concept_kind,
        ua=1.0 - float(concept_accuracy[target_concept]),
        ira=fmean(float(concept_accuracy[name]) for name in concepts if name != target_concept),
        cra=fmean(float(cross_domain_accuracy[name]) for name in cross_concepts),
        fid=fid,
    )


def aggregate_unlearncanvas_metrics(rows: Sequence[UnlearnCanvasMetricRow]) -> dict[str, float | int]:
    """Macro-average the official per-concept metrics."""
    if not rows:
        raise ValueError("at least one metric row is required")
    kinds = {row.concept_kind for row in rows}
    if len(kinds) != 1:
        raise ValueError("style and object rows must be summarized separately")
    result: dict[str, float | int] = {
        "n_concepts": len(rows),
        "mean_ua": fmean(row.ua for row in rows),
        "mean_ira": fmean(row.ira for row in rows),
        "mean_cra": fmean(row.cra for row in rows),
    }
    fids = [float(row.fid) for row in rows if row.fid is not None]
    if fids:
        result["mean_fid"] = fmean(fids)
    return result


@dataclass(frozen=True)
class ObjectSweepRow:
    """One object-unlearning parameter result at the official sweep seed."""

    target_concept: str
    percentile: float
    multiplier: float
    ua: float
    ira: float

    def __post_init__(self) -> None:
        if self.target_concept not in UNLEARNCANVAS_OBJECTS:
            raise ValueError("object sweep target must belong to UnlearnCanvas")
        if not all(math.isfinite(value) for value in (self.percentile, self.multiplier, self.ua, self.ira)):
            raise ValueError("object sweep values must be finite")

    @property
    def selection_score(self) -> float:
        return (self.ua + self.ira) / 2.0


def compute_object_sweep_metric_row(
    *,
    target_concept: str,
    percentile: float,
    multiplier: float,
    object_accuracy: Mapping[str, float],
) -> ObjectSweepRow:
    """Compute the released object-sweep UA/IRA pair from classifier accuracy."""
    if set(UNLEARNCANVAS_OBJECTS) - set(object_accuracy):
        raise ValueError("object accuracy does not cover the official vocabulary")
    return ObjectSweepRow(
        target_concept=target_concept,
        percentile=percentile,
        multiplier=multiplier,
        ua=1.0 - float(object_accuracy[target_concept]),
        ira=fmean(float(object_accuracy[name]) for name in UNLEARNCANVAS_OBJECTS if name != target_concept),
    )


def select_object_hyperparameters(rows: Sequence[ObjectSweepRow]) -> dict[str, ObjectSweepRow]:
    """Select each object's percentile/multiplier by maximum mean of UA and IRA."""
    selected: dict[str, ObjectSweepRow] = {}
    for row in rows:
        incumbent = selected.get(row.target_concept)
        if incumbent is None or row.selection_score > incumbent.selection_score:
            selected[row.target_concept] = row
    missing = set(UNLEARNCANVAS_OBJECTS) - set(selected)
    if missing:
        raise ValueError(f"sweep rows missing objects: {', '.join(sorted(missing))}")
    return selected
