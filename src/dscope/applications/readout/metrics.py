"""Rank AUROC and scene-clustered bootstrap intervals."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray


def average_ranks(values: ArrayLike, axis: int = 0) -> NDArray[np.float64]:
    """1-based ranks along ``axis`` with ties sharing their average rank."""
    array = np.moveaxis(np.asarray(values, dtype=np.float64), axis, 0)
    count = array.shape[0]
    order = np.argsort(array, axis=0, kind="mergesort")
    ordered = np.take_along_axis(array, order, axis=0)
    positions = np.broadcast_to(np.arange(count).reshape((-1,) + (1,) * (array.ndim - 1)), array.shape)
    starts_group = np.ones(array.shape, dtype=np.bool_)
    starts_group[1:] = ordered[1:] != ordered[:-1]
    ends_group = np.ones(array.shape, dtype=np.bool_)
    ends_group[:-1] = starts_group[1:]
    first = np.maximum.accumulate(np.where(starts_group, positions, 0), axis=0)
    last = np.flip(np.minimum.accumulate(np.flip(np.where(ends_group, positions, count - 1), axis=0), axis=0), axis=0)
    ranks = np.empty(array.shape, dtype=np.float64)
    np.put_along_axis(ranks, order, (first + last) / 2.0 + 1.0, axis=0)
    return np.moveaxis(ranks, 0, axis)


def auroc_columns(labels: ArrayLike, scores: ArrayLike) -> NDArray[np.float64]:
    """Mann-Whitney AUROC of every score column; higher scores predict label 1."""
    y = np.asarray(labels).astype(np.int64)
    values = np.asarray(scores, dtype=np.float64)
    if values.shape[0] != y.shape[0]:
        raise ValueError("labels and scores must have the same number of rows")
    positives = int(y.sum())
    negatives = len(y) - positives
    if positives == 0 or negatives == 0:
        raise ValueError("AUROC needs both label classes")
    ranks = average_ranks(values, axis=0)
    result = (ranks[y == 1].sum(axis=0) - positives * (positives + 1) / 2) / (positives * negatives)
    return np.asarray(result, dtype=np.float64)


def auroc(labels: ArrayLike, scores: ArrayLike) -> float:
    """Mann-Whitney AUROC with average ranks for one score vector."""
    return float(auroc_columns(labels, np.asarray(scores, dtype=np.float64)[:, None])[0])


def cluster_groups(clusters: Sequence[str] | NDArray[Any]) -> list[NDArray[np.intp]]:
    """Row indices of each cluster, in sorted cluster-name order."""
    names = np.asarray(clusters)
    return [np.flatnonzero(names == name) for name in np.unique(names)]


def cluster_resamples(
    groups: Sequence[NDArray[np.intp]],
    *,
    resamples: int,
    seed: int,
) -> list[NDArray[np.intp]]:
    """Draw clusters with replacement; each resample concatenates the drawn clusters' rows."""
    rng = np.random.default_rng(seed)
    return [
        np.concatenate([groups[index] for index in rng.integers(len(groups), size=len(groups))])
        for _ in range(resamples)
    ]


def scene_bootstrap_auroc(
    labels: ArrayLike,
    method_scores: Mapping[str, ArrayLike],
    clusters: Sequence[str] | NDArray[Any],
    *,
    resamples: int = 1000,
    seed: int = 2026,
    interval: tuple[float, float] = (2.5, 97.5),
) -> dict[str, Any]:
    """AUROC and percentile interval per method, resampling whole scenes.

    Rows whose label is NaN are excluded before clustering. Every method is
    scored on the same resamples; one-class resamples are skipped and counted.
    """
    y_all = np.asarray(labels, dtype=np.float64)
    resolved = np.isfinite(y_all)
    y = y_all[resolved].astype(np.int64)
    scores = {name: np.asarray(values, dtype=np.float64)[resolved] for name, values in method_scores.items()}
    names = np.asarray(clusters)[resolved]
    groups = cluster_groups(names)
    result: dict[str, Any] = {
        "n_resolved": len(y),
        "n_uncertain": int((~resolved).sum()),
        "n_positive": int(y.sum()),
        "n_negative": len(y) - int(y.sum()),
        "n_scene_clusters": len(groups),
        "bootstrap_resamples": resamples,
        "bootstrap_seed": seed,
        "bootstrap_valid": 0,
        "bootstrap_invalid_one_class": resamples,
        "methods": {name: {"auroc": None, "ci95": None} for name in scores},
    }
    if len(np.unique(y)) != 2:
        result["reason"] = "AUROC unavailable: resolved labels do not contain both classes"
        return result
    samples: dict[str, list[float]] = {name: [] for name in scores}
    valid = 0
    for indices in cluster_resamples(groups, resamples=resamples, seed=seed):
        if len(np.unique(y[indices])) != 2:
            continue
        valid += 1
        for name, values in scores.items():
            samples[name].append(auroc(y[indices], values[indices]))
    result["bootstrap_valid"] = valid
    result["bootstrap_invalid_one_class"] = resamples - valid
    result["methods"] = {
        name: {
            "auroc": auroc(y, values),
            "ci95": [float(bound) for bound in np.percentile(samples[name], interval)] if valid else None,
        }
        for name, values in scores.items()
    }
    return result


def paired_bootstrap_auroc_delta(
    labels: ArrayLike,
    scores: ArrayLike,
    clusters: Sequence[str] | NDArray[Any],
    *,
    reference_column: int,
    resamples: int = 1000,
    seed: int = 2026,
    interval: tuple[float, float] = (2.5, 97.5),
) -> dict[str, Any]:
    """Percentile interval of each column's AUROC minus the reference column's, on shared scene resamples."""
    y = np.asarray(labels).astype(np.int64)
    values = np.asarray(scores, dtype=np.float64)
    groups = cluster_groups(clusters)
    deltas = []
    for indices in cluster_resamples(groups, resamples=resamples, seed=seed):
        if len(np.unique(y[indices])) != 2:
            continue
        aurocs = auroc_columns(y[indices], values[indices])
        deltas.append(aurocs - aurocs[reference_column])
    point = auroc_columns(y, values)
    if not deltas:
        return {"delta": (point - point[reference_column]).tolist(), "ci95": None, "valid_bootstraps": 0}
    low, high = np.percentile(np.stack(deltas), interval, axis=0)
    return {
        "delta": (point - point[reference_column]).tolist(),
        "ci95": [[float(a), float(b)] for a, b in zip(low, high, strict=True)],
        "valid_bootstraps": len(deltas),
    }
