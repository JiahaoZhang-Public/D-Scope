"""Match text queries against a ``FeatureIndex`` by cosine similarity (paper Sec. 3.2).

The query vector is L2-normalised and scored against the index's normalised
visual centroids. ``retrieve_embedding`` returns the top-1 feature, breaking
near-ties (``torch.isclose``, ``atol=1e-8``, ``rtol=1e-7``) towards the lowest
feature ID. ``top_k_matches`` repeats that rule on the remaining features, so
its first match is always the top-1 match.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor

from dscope.index.index import FeatureIndex

__all__ = ["FeatureMatch", "retrieve", "retrieve_embedding", "top_k_matches"]


@dataclass(frozen=True)
class FeatureMatch:
    """One deterministic text-to-feature retrieval result."""

    feature_id: int
    score: float
    query: str
    index_sha256: str


def retrieve(index: FeatureIndex, query: str, encode_text: Callable[[str], Tensor]) -> FeatureMatch:
    """Return cosine top-1 with feature-ID tie-breaking."""
    query = query.strip()
    if not query:
        raise ValueError("feature query must not be empty")
    return retrieve_embedding(index, query, encode_text(query))


def _normalized_query(index: FeatureIndex, query: str, query_embedding: Tensor) -> tuple[str, Tensor]:
    query = query.strip()
    if not query:
        raise ValueError("feature query must not be empty")
    query_embedding = query_embedding.detach().float().cpu().reshape(-1)
    if query_embedding.shape != (index.embeddings.shape[1],):
        raise ValueError(f"query embedding must be [{index.embeddings.shape[1]}], got {tuple(query_embedding.shape)}")
    if not bool(torch.isfinite(query_embedding).all()):
        raise ValueError("query embedding contains non-finite values")
    return query, query_embedding / query_embedding.norm().clamp_min(1e-12)


def retrieve_embedding(index: FeatureIndex, query: str, query_embedding: Tensor) -> FeatureMatch:
    """Return cosine top-1 from an already computed query embedding."""
    query, query_embedding = _normalized_query(index, query, query_embedding)
    scores = index.embeddings @ query_embedding
    best_score = scores.max()
    tied_rows = torch.nonzero(torch.isclose(scores, best_score, atol=1e-8, rtol=1e-7)).reshape(-1)
    tied_ids = index.feature_ids[tied_rows]
    winner = tied_rows[torch.argmin(tied_ids)]
    return FeatureMatch(
        feature_id=int(index.feature_ids[winner]),
        score=float(scores[winner]),
        query=query,
        index_sha256=index.manifest_sha256,
    )


def top_k_matches(index: FeatureIndex, query: str, query_embedding: Tensor, *, top_k: int) -> list[FeatureMatch]:
    """Return the ``top_k`` best features in rank order (fewer if the index is smaller).

    Rank ``r`` applies the top-1 rule of ``retrieve_embedding`` to the features
    not yet ranked, so ``top_k_matches(..., top_k=1)[0] == retrieve_embedding(...)``.
    """
    if top_k <= 0:
        raise ValueError("top_k must be positive")
    query, query_embedding = _normalized_query(index, query, query_embedding)
    scores = index.embeddings @ query_embedding
    remaining = torch.ones_like(scores, dtype=torch.bool)
    matches: list[FeatureMatch] = []
    for _ in range(min(top_k, int(scores.numel()))):
        best_score = scores.masked_fill(~remaining, -torch.inf).max()
        tied = remaining & torch.isclose(scores, best_score, atol=1e-8, rtol=1e-7)
        tied_rows = torch.nonzero(tied).reshape(-1)
        winner = tied_rows[torch.argmin(index.feature_ids[tied_rows])]
        matches.append(
            FeatureMatch(
                feature_id=int(index.feature_ids[winner]),
                score=float(scores[winner]),
                query=query,
                index_sha256=index.manifest_sha256,
            )
        )
        remaining[winner] = False
    return matches
