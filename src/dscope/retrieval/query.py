"""Direct and contrastive retrieval queries (paper Sec. 3.2).

A query names a target concept, and for contrastive retrieval a base concept to
subtract: the case's ``source_conflict_concept`` when it has one, otherwise its
``region_concept``. ``feature_query`` gives the query label (``"target"`` or
``"target - base"``) and ``feature_query_embeddings`` the query vectors to
match against a ``FeatureIndex`` (``dscope.retrieval.match``).

Contrastive query vectors are ``encode(target) - encode(base)`` computed on the
**raw, unnormalised** text-encoder outputs; the difference is L2-normalised
only when it is matched. The paper describes the contrastive direction as a
difference of normalised embeddings; the code intentionally keeps the behaviour
of the implementation that produced the reported retrieval scores (see
``docs/reproduce.md``).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

import torch
from torch import Tensor

__all__ = ["ConceptQuery", "QueryCase", "RetrievalStrategy", "feature_query", "feature_query_embeddings"]

RetrievalStrategy = Literal["direct", "contrastive"]


class QueryCase(Protocol):
    """The concept fields of a retrieval case (a benchmark case satisfies it)."""

    @property
    def target_concept(self) -> str: ...

    @property
    def source_conflict_concept(self) -> str | None: ...

    @property
    def region_concept(self) -> str: ...


@dataclass(frozen=True)
class ConceptQuery:
    """A retrieval case given directly as concept text; ``source_conflict_concept`` is the contrastive base."""

    target_concept: str
    source_conflict_concept: str | None = None
    region_concept: str = ""


def feature_query(case: QueryCase, strategy: RetrievalStrategy = "direct") -> str:
    """Return the retrieval query label for one case."""
    if strategy == "direct":
        return case.target_concept
    if strategy != "contrastive":
        raise ValueError(f"unsupported retrieval strategy: {strategy}")
    base = case.source_conflict_concept or case.region_concept
    return f"{case.target_concept} - {base}"


def feature_query_embeddings(
    cases: Sequence[QueryCase],
    strategy: RetrievalStrategy,
    encode_text: Callable[[str], Tensor],
) -> dict[str, Tensor]:
    """Encode the direct or contrastive retrieval query of every case, keyed by query label.

    Each distinct concept text is encoded once, in sorted order. A direct query
    is the raw encoding of the target concept. A contrastive query is the
    difference of the **raw, unnormalised** encodings of target and base
    (legacy behaviour kept on purpose; the paper text describes normalised
    embeddings, see the module docstring). A contrastive difference that is
    non-finite or zero is an error.
    """
    query_parts: dict[str, tuple[str, str | None]] = {}
    for case in cases:
        query = feature_query(case, strategy)
        base = None if strategy == "direct" else case.source_conflict_concept or case.region_concept
        query_parts[query] = (case.target_concept, base)
    texts = sorted({text for target, base in query_parts.values() for text in (target, base) if text is not None})
    encoded = {text: encode_text(text) for text in texts}
    embeddings: dict[str, Tensor] = {}
    for query, (target, base) in query_parts.items():
        embedding = encoded[target]
        if base is not None:
            embedding = embedding - encoded[base]
            if not bool(torch.isfinite(embedding).all()) or float(embedding.norm()) == 0.0:
                raise ValueError(f"contrastive retrieval query has no finite direction: {query}")
        embeddings[query] = embedding
    return embeddings
