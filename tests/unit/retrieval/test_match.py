"""Cosine matching against a ``FeatureIndex`` (``dscope.retrieval.match``)."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from dscope.index.index import FeatureIndex
from dscope.retrieval.match import retrieve, retrieve_embedding, top_k_matches


def _index(tmp_path: Path, feature_ids: list[int], embeddings: torch.Tensor) -> FeatureIndex:
    payload = tmp_path / "index.safetensors"
    save_file({"feature_ids": torch.tensor(feature_ids), "visual_embeddings": embeddings}, str(payload))
    manifest = tmp_path / "manifest.json"
    body = {
        "record_schema": "e303-feature-index.v1",
        "unit_id": "unit-a",
        "checkpoint_sha256": "a" * 64,
        "encoder": {"model": "siglip", "revision": "revision-a"},
        "payload": {"path": payload.name, "sha256": hashlib.sha256(payload.read_bytes()).hexdigest()},
    }
    manifest.write_text(json.dumps(body), encoding="utf-8")
    return FeatureIndex.load(manifest)


def test_feature_index_top1_ties_break_on_lowest_feature_id(tmp_path: Path) -> None:
    index = _index(tmp_path, [9, 3, 7], torch.eye(3))

    match = retrieve(index, "red", lambda _query: torch.tensor([1.0, 1.0, 0.0]))

    assert match.feature_id == 3
    assert match.score == pytest.approx(1.0 / math.sqrt(2.0))
    assert match.index_sha256 == index.manifest_sha256


def test_retrieve_strips_the_query_before_encoding(tmp_path: Path) -> None:
    index = _index(tmp_path, [9, 3, 7], torch.eye(3))
    seen: list[str] = []

    match = retrieve(index, "  red  ", lambda query: seen.append(query) or torch.tensor([0.0, 0.0, 2.0]))

    assert seen == ["red"]
    assert (match.feature_id, match.query) == (7, "red")


def test_retrieve_embedding_validates_the_query(tmp_path: Path) -> None:
    index = _index(tmp_path, [9, 3, 7], torch.eye(3))
    with pytest.raises(ValueError, match="must not be empty"):
        retrieve_embedding(index, "  ", torch.ones(3))
    with pytest.raises(ValueError, match="query embedding must be"):
        retrieve_embedding(index, "q", torch.ones(4))
    with pytest.raises(ValueError, match="non-finite"):
        retrieve_embedding(index, "q", torch.tensor([1.0, float("nan"), 0.0]))


def test_top_k_matches_rank_by_score_then_lowest_feature_id(tmp_path: Path) -> None:
    embeddings = torch.nn.functional.normalize(
        torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [-1.0, 0.0]]), dim=1
    )
    index = _index(tmp_path, [40, 10, 20, 30, 50], embeddings)
    query = torch.tensor([3.0, 0.0])

    matches = top_k_matches(index, "q", query, top_k=4)

    assert [match.feature_id for match in matches] == [30, 40, 20, 10]
    assert matches[0] == retrieve_embedding(index, "q", query)
    assert [match.score for match in matches] == pytest.approx([1.0, 1.0, 2**-0.5, 0.0])
    assert len(top_k_matches(index, "q", query, top_k=10)) == 5
    with pytest.raises(ValueError, match="top_k"):
        top_k_matches(index, "q", query, top_k=0)
