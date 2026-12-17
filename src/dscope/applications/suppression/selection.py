"""Concept-feature selection for style suppression (paper App. F, "Feature selection").

SAeUron's score: a feature's share of the target concept's total mean
activation minus its share of the other concepts' total mean activation.
Gates are all-concept mean activations of the selected features, and scaling
factors are the target-concept mean activation times the intervention
multiplier (``-1`` in the paper).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = [
    "FeatureSelection",
    "all_concept_activation_thresholds",
    "concept_specificity",
    "concept_specificity_from_dictionary",
    "feature_scaling_factors",
    "select_concept_features",
    "select_top_concept_features",
]


def _feature_means(values: ArrayLike, *, name: str) -> NDArray[np.float64]:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim == 0 or array.shape[-1] == 0:
        raise ValueError(f"{name} must have a non-empty feature axis")
    if not np.isfinite(array).all() or (array < -1e-12).any():
        raise ValueError(f"{name} must contain finite non-negative SAE activations")
    if array.ndim == 1:
        return array
    return np.asarray(array.mean(axis=tuple(range(array.ndim - 1))), dtype=np.float64)


def concept_specificity(
    target_activations: ArrayLike,
    other_concept_activations: ArrayLike,
    *,
    epsilon: float = 1e-8,
) -> NDArray[np.float64]:
    """Compute target activation share minus all-other-concepts share."""
    if epsilon <= 0.0:
        raise ValueError("epsilon must be positive")
    target_mean = _feature_means(target_activations, name="target_activations")
    other_mean = _feature_means(other_concept_activations, name="other_concept_activations")
    if target_mean.shape != other_mean.shape:
        raise ValueError("target and other-concept activations must have the same feature dimension")
    target_share = target_mean / (float(target_mean.sum()) + epsilon)
    other_share = other_mean / (float(other_mean.sum()) + epsilon)
    return np.asarray(target_share - other_share, dtype=np.float64)


def concept_specificity_from_dictionary(
    concept_activations: Mapping[str, ArrayLike],
    target_concept: str,
    *,
    epsilon: float = 1e-8,
) -> NDArray[np.float64]:
    """Apply SAeUron's score using concatenated samples from every other concept."""
    if target_concept not in concept_activations:
        raise ValueError(f"unknown target concept: {target_concept!r}")
    other_arrays = [np.asarray(value) for name, value in concept_activations.items() if name != target_concept]
    if not other_arrays:
        raise ValueError("feature importance requires at least one non-target concept")
    return concept_specificity(
        concept_activations[target_concept],
        np.concatenate(other_arrays, axis=0),
        epsilon=epsilon,
    )


@dataclass(frozen=True)
class FeatureSelection:
    """Strict percentile-selected concept features."""

    feature_ids: tuple[int, ...]
    scores: tuple[float, ...]
    threshold: float
    percentile: float

    def __post_init__(self) -> None:
        if not self.feature_ids or len(self.feature_ids) != len(self.scores):
            raise ValueError("feature selection must contain parallel non-empty IDs and scores")
        if len(self.feature_ids) != len(set(self.feature_ids)):
            raise ValueError("selected feature IDs must be unique")
        if not math.isfinite(self.threshold) or not all(math.isfinite(score) for score in self.scores):
            raise ValueError("selection scores and threshold must be finite")

    @property
    def selection_rule(self) -> str:
        return f"strict_percentile:{self.percentile:g}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_ids": list(self.feature_ids),
            "scores": list(self.scores),
            "threshold": self.threshold,
            "percentile": self.percentile,
            "selection_rule": self.selection_rule,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> FeatureSelection:
        raw_ids = value.get("feature_ids")
        raw_scores = value.get("scores")
        if not isinstance(raw_ids, list) or not isinstance(raw_scores, list):
            raise TypeError("feature_ids and scores must be lists")
        return cls(
            feature_ids=tuple(int(feature_id) for feature_id in raw_ids),
            scores=tuple(float(score) for score in raw_scores),
            threshold=float(value["threshold"]),
            percentile=float(value["percentile"]),
        )


def select_concept_features(scores: ArrayLike, *, percentile: float) -> FeatureSelection:
    """Select every feature strictly above the requested score percentile."""
    array = np.asarray(scores, dtype=np.float64)
    if array.ndim != 1 or array.size == 0 or not np.isfinite(array).all():
        raise ValueError("scores must be a non-empty finite vector")
    if not 0.0 <= percentile <= 100.0:
        raise ValueError("percentile must be in [0, 100]")
    threshold = float(np.quantile(array, percentile / 100.0))
    selected = np.flatnonzero(array > threshold)
    if selected.size == 0:
        raise ValueError("percentile rule selected no features")
    ordered = sorted(
        (int(feature_id) for feature_id in selected),
        key=lambda feature_id: (-array[feature_id], feature_id),
    )
    return FeatureSelection(
        feature_ids=tuple(ordered),
        scores=tuple(float(array[feature_id]) for feature_id in ordered),
        threshold=threshold,
        percentile=float(percentile),
    )


def select_top_concept_features(scores: ArrayLike, *, count: int = 1) -> tuple[int, ...]:
    """Select a fixed number of highest-scoring features with stable tie-breaking."""
    array = np.asarray(scores, dtype=np.float64)
    if array.ndim != 1 or array.size == 0 or not np.isfinite(array).all():
        raise ValueError("scores must be a non-empty finite vector")
    if not 0 < count <= array.size:
        raise ValueError("count must be in [1, number of features]")
    ordered = sorted(range(array.size), key=lambda feature_id: (-array[feature_id], feature_id))
    return tuple(int(feature_id) for feature_id in ordered[:count])


def all_concept_activation_thresholds(
    concept_activations: Mapping[str, ArrayLike],
    feature_ids: Sequence[int],
) -> NDArray[np.float64]:
    """Average selected-feature activation over all concepts, equally by concept."""
    if not concept_activations:
        raise ValueError("concept_activations must not be empty")
    ids = np.asarray(feature_ids, dtype=np.int64)
    if ids.ndim != 1 or ids.size == 0:
        raise ValueError("feature_ids must be a non-empty vector")
    concept_means = np.stack(
        [_feature_means(values, name=f"concept_activations[{name!r}]") for name, values in concept_activations.items()]
    )
    if (ids < 0).any() or (ids >= concept_means.shape[1]).any():
        raise ValueError("feature ID is outside the activation dictionary")
    return np.asarray(concept_means[:, ids].mean(axis=0), dtype=np.float64)


def feature_scaling_factors(
    target_activations: ArrayLike,
    feature_ids: Sequence[int],
    *,
    multiplier: float,
) -> NDArray[np.float64]:
    """Multiply target-concept mean activations by SAeUron's intervention multiplier."""
    if not math.isfinite(multiplier):
        raise ValueError("multiplier must be finite")
    means = _feature_means(target_activations, name="target_activations")
    ids = np.asarray(feature_ids, dtype=np.int64)
    if ids.ndim != 1 or ids.size == 0 or (ids < 0).any() or (ids >= means.size).any():
        raise ValueError("feature_ids must be a valid non-empty vector")
    return np.asarray(means[ids] * multiplier, dtype=np.float64)
