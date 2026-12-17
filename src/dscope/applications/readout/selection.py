"""Text-based and discovery-label feature selection."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from dscope.applications.readout.metrics import auroc_columns


def _unit_rows(values: ArrayLike) -> NDArray[np.float64]:
    array = np.asarray(values, dtype=np.float64)
    norms = np.linalg.norm(array, axis=-1, keepdims=True)
    if not np.all(norms > 0):
        raise ValueError("embeddings must have non-zero norm")
    return np.asarray(array / norms, dtype=np.float64)


def text_contrast_scores(
    embeddings: ArrayLike,
    positive_text: ArrayLike,
    negative_text: ArrayLike,
) -> NDArray[np.float64]:
    """Cosine to the positive text minus cosine to the negative text, per row.

    Rows are feature visual centroids for text-based selection, or final-image
    embeddings for the image baseline; all inputs are L2-normalized first.
    """
    rows = _unit_rows(embeddings)
    if rows.ndim != 2:
        raise ValueError("embeddings must be a [rows, dim] matrix")
    positive = _unit_rows(positive_text).reshape(-1)
    negative = _unit_rows(negative_text).reshape(-1)
    if positive.shape != (rows.shape[1],) or negative.shape != (rows.shape[1],):
        raise ValueError("text embeddings must match the embedding width")
    return np.asarray(rows @ positive - rows @ negative, dtype=np.float64)


def rank_text_contrast(
    scores: ArrayLike,
    feature_ids: ArrayLike,
    *,
    top: int = 10,
) -> list[dict[str, Any]]:
    """Features by descending contrast score; ties go to the lower feature ID."""
    values = np.asarray(scores, dtype=np.float64)
    ids = np.asarray(feature_ids, dtype=np.int64)
    if values.shape != ids.shape or values.ndim != 1 or values.size == 0:
        raise ValueError("scores and feature_ids must be parallel non-empty vectors")
    order = np.lexsort((ids, -values))[:top]
    return [{"feature_id": int(ids[index]), "score": float(values[index])} for index in order]


def select_discovery_feature(scores: ArrayLike, labels: ArrayLike) -> dict[str, Any]:
    """Pick the feature column with the largest discovery AUROC.

    ``scores`` is ``[images, features]`` with column ``i`` holding feature ``i``;
    labels are 1/0 with NaN for excluded images. The lowest ID wins exact ties.
    """
    values = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] != y.shape[0]:
        raise ValueError("scores must be [images, features] and aligned with labels")
    resolved = np.isfinite(y)
    aurocs = auroc_columns(y[resolved], values[resolved])
    feature_id = int(np.argmax(aurocs))
    return {
        "selected_feature_id": feature_id,
        "discovery_auroc": float(aurocs[feature_id]),
        "discovery_tie_count": int(np.sum(aurocs == aurocs[feature_id])),
        "n_discovery_resolved": int(resolved.sum()),
        "n_discovery_uncertain": int((~resolved).sum()),
        "aurocs": aurocs,
    }
