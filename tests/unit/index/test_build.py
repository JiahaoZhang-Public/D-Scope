"""Visual-centroid index build (``dscope.index.build``)."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import load_file

from dscope.hub.digest import sha256_file
from dscope.index import build
from dscope.index.build import activation_weighted_centroids, build_feature_index
from dscope.index.index import FeatureIndex
from dscope.sae.base import SAEType


def test_activation_weighted_centroids_are_normalized_and_weight_sensitive() -> None:
    embeddings = torch.tensor(
        [
            [[1.0, 0.0], [0.0, 1.0]],
            [[1.0, 0.0], [0.0, 1.0]],
        ]
    )
    activations = torch.tensor([[3.0, 1.0], [1.0, 3.0]])

    centroids = activation_weighted_centroids(embeddings, activations)

    assert torch.allclose(centroids.norm(dim=1), torch.ones(2))
    assert centroids[0, 0] > centroids[0, 1]
    assert centroids[1, 1] > centroids[1, 0]


def test_activation_weighted_centroids_require_positive_mass() -> None:
    with pytest.raises(ValueError, match="positive activation mass"):
        activation_weighted_centroids(torch.ones(1, 2, 3), torch.tensor([[0.0, -1.0]]))


@pytest.mark.parametrize("family", ["topk", "jumprelu", "vanilla_l1"])
def test_build_feature_index_supports_every_sae_family(
    family: SAEType,
    tmp_path: Path,
    activation_cache: Path,
    sae_checkpoint: Callable[[SAEType, str], Path],
    fake_visual_encoder: Any,
    fake_encoder_config: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(build, "build_visual_encoder", fake_visual_encoder)
    checkpoint = sae_checkpoint(family, f"toy__{family}")
    output = tmp_path / "index"

    manifest = build_feature_index(
        cache_manifest_path=activation_cache,
        unit_id=f"toy__{family}",
        checkpoint_path=checkpoint,
        expected_checkpoint_sha256=sha256_file(checkpoint),
        output_dir=output,
        encoder_config=fake_encoder_config,
        top_units=3,
        crop_scale=2.0,
        device="cpu",
        sae_batch_tokens=5,
        feature_batch_size=3,
    )

    assert manifest["record_schema"] == "e303-feature-index.v1"
    assert manifest["evidence"]["dictionary_feature_count"] == 16
    assert manifest["evidence"]["activation_cache_environment"] == "toy_env"
    payload = load_file(str(output / "index.safetensors"))
    assert payload["visual_embeddings"].dtype == torch.float16
    assert payload["feature_ids"].numel() == manifest["evidence"]["eligible_feature_count"] > 0
    index = FeatureIndex.load(output / "manifest.json", expected_unit_id=f"toy__{family}")
    complete = json.loads((output / "COMPLETE.json").read_text())
    assert complete["manifest_sha256"] == index.manifest_sha256
    assert complete["embedding_dim"] == 4


def test_build_feature_index_honours_max_features(
    tmp_path: Path,
    activation_cache: Path,
    sae_checkpoint: Callable[[SAEType, str], Path],
    fake_visual_encoder: Any,
    fake_encoder_config: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(build, "build_visual_encoder", fake_visual_encoder)
    checkpoint = sae_checkpoint("vanilla_l1", "toy")

    build_feature_index(
        cache_manifest_path=activation_cache,
        unit_id="toy",
        checkpoint_path=checkpoint,
        expected_checkpoint_sha256=sha256_file(checkpoint),
        output_dir=tmp_path / "index",
        encoder_config=fake_encoder_config,
        top_units=2,
        crop_scale=4.0,
        device="cpu",
        sae_batch_tokens=16,
        feature_batch_size=2,
        max_features=5,
    )

    assert int(load_file(str(tmp_path / "index" / "index.safetensors"))["feature_ids"].max()) < 5
