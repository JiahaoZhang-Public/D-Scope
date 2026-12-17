"""Direct and contrastive retrieval queries (``dscope.retrieval.query``)."""

from __future__ import annotations

from dataclasses import dataclass

import pytest
import torch

from dscope.retrieval.query import ConceptQuery, feature_query, feature_query_embeddings


@dataclass(frozen=True)
class _Case:
    """The concept fields of a benchmark case."""

    target_concept: str
    region_concept: str
    source_conflict_concept: str | None
    steering_instruction: str = ""


def _case() -> _Case:
    return _Case(
        target_concept="red",
        region_concept="dress",
        source_conflict_concept=None,
        steering_instruction="make the dress red",
    )


def test_sae_retrieval_uses_visual_target_concept() -> None:
    case = _case()

    assert case.steering_instruction == "make the dress red"
    assert feature_query(case) == "red"


def test_contrastive_retrieval_subtracts_the_case_base_concept() -> None:
    case = _case()
    encoded = {
        "red": torch.tensor([2.0, 1.0]),
        "dress": torch.tensor([1.0, 1.0]),
    }
    calls: list[str] = []

    def encode(text: str) -> torch.Tensor:
        calls.append(text)
        return encoded[text]

    embeddings = feature_query_embeddings([case], "contrastive", encode)

    assert feature_query(case, "contrastive") == "red - dress"
    assert calls == ["dress", "red"]
    assert torch.equal(embeddings["red - dress"], torch.tensor([1.0, 0.0]))


def test_contrastive_base_prefers_the_source_conflict_concept() -> None:
    case = _Case(target_concept="red dress", region_concept="dress", source_conflict_concept="green dress")

    assert feature_query(case, "contrastive") == "red dress - green dress"


def test_contrastive_queries_subtract_raw_unnormalized_encodings() -> None:
    encoded = {"target": torch.tensor([4.0, 0.0]), "base": torch.tensor([0.0, 1.0])}

    embeddings = feature_query_embeddings([ConceptQuery("target", "base")], "contrastive", encoded.__getitem__)

    # A difference of normalized encodings would be [1, -1]; the legacy query keeps raw magnitudes.
    assert torch.equal(embeddings["target - base"], torch.tensor([4.0, -1.0]))


def test_each_concept_text_is_encoded_once() -> None:
    cases = [ConceptQuery("red", "dress"), ConceptQuery("red", "dress"), ConceptQuery("red", "car")]
    calls: list[str] = []

    def encode(text: str) -> torch.Tensor:
        calls.append(text)
        return torch.tensor([float(len(calls)), 1.0])

    direct = feature_query_embeddings(cases, "direct", encode)
    assert list(direct) == ["red"]
    calls.clear()
    contrastive = feature_query_embeddings(cases, "contrastive", encode)

    assert calls == ["car", "dress", "red"]
    assert sorted(contrastive) == ["red - car", "red - dress"]


def test_contrastive_query_without_direction_is_an_error() -> None:
    with pytest.raises(ValueError, match="no finite direction"):
        feature_query_embeddings([ConceptQuery("a", "b")], "contrastive", lambda _text: torch.ones(4))


def test_unknown_strategy_is_an_error() -> None:
    with pytest.raises(ValueError, match="unsupported retrieval strategy"):
        feature_query(ConceptQuery("a"), "other")  # type: ignore[arg-type]
