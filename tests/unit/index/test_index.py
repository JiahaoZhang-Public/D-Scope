"""Loading and validating a ``FeatureIndex`` (``dscope.index.index``)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from dscope.index.index import FeatureIndex


def _write_index(tmp_path: Path, *, checkpoint: str = "a" * 64) -> Path:
    payload = tmp_path / "index.safetensors"
    save_file(
        {
            "feature_ids": torch.tensor([9, 3, 7]),
            "visual_embeddings": torch.eye(3),
        },
        str(payload),
    )
    manifest = tmp_path / "manifest.json"
    body = {
        "record_schema": "e303-feature-index.v1",
        "unit_id": "unit-a",
        "checkpoint_sha256": checkpoint,
        "encoder": {"model": "siglip", "revision": "revision-a"},
        "evidence": {
            "top_unique_images": 64,
            "centroid": "positive-activation-weighted mean",
        },
        "payload": {
            "path": payload.name,
            "sha256": hashlib.sha256(payload.read_bytes()).hexdigest(),
            "feature_ids_tensor": "feature_ids",
            "embedding_tensor": "visual_embeddings",
        },
    }
    manifest.write_text(json.dumps(body), encoding="utf-8")
    return manifest


def test_feature_index_is_bound_to_unit_checkpoint_and_manifest(tmp_path: Path) -> None:
    manifest = _write_index(tmp_path)
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()

    index = FeatureIndex.load(
        manifest,
        expected_unit_id="unit-a",
        expected_checkpoint_sha256="a" * 64,
        expected_manifest_sha256=digest,
    )

    assert index.feature_ids.tolist() == [9, 3, 7]
    assert index.evidence_count == 64
    assert index.embedding_variant == "positive-activation-weighted mean"
    assert (index.encoder_model, index.encoder_revision) == ("siglip", "revision-a")
    with pytest.raises(ValueError, match="different SAE checkpoint"):
        FeatureIndex.load(manifest, expected_checkpoint_sha256="b" * 64)
    with pytest.raises(ValueError, match="different SAE unit"):
        FeatureIndex.load(manifest, expected_unit_id="unit-b")
    with pytest.raises(ValueError, match="unit registry"):
        FeatureIndex.load(manifest, expected_manifest_sha256="0" * 64)


def test_feature_index_rejects_non_normalized_payload(tmp_path: Path) -> None:
    manifest = _write_index(tmp_path)
    payload = tmp_path / "index.safetensors"
    save_file(
        {
            "feature_ids": torch.tensor([1, 2]),
            "visual_embeddings": torch.tensor([[2.0, 0.0], [0.0, 1.0]]),
        },
        str(payload),
    )
    body = json.loads(manifest.read_text())
    body["payload"]["sha256"] = hashlib.sha256(payload.read_bytes()).hexdigest()
    manifest.write_text(json.dumps(body), encoding="utf-8")

    with pytest.raises(ValueError, match="L2-normalized"):
        FeatureIndex.load(manifest)


def test_feature_index_rejects_tampered_payload_and_schema(tmp_path: Path) -> None:
    manifest = _write_index(tmp_path)
    body = json.loads(manifest.read_text())
    body["payload"]["sha256"] = "0" * 64
    manifest.write_text(json.dumps(body), encoding="utf-8")
    with pytest.raises(ValueError, match="payload SHA256"):
        FeatureIndex.load(manifest)
    body["record_schema"] = "other"
    manifest.write_text(json.dumps(body), encoding="utf-8")
    with pytest.raises(ValueError, match="unsupported feature-index schema"):
        FeatureIndex.load(manifest)


def test_feature_index_loads_from_a_symlinked_snapshot(tmp_path: Path) -> None:
    """Hugging Face cache layout: snapshot files are symlinks to content-addressed blobs."""
    blobs = tmp_path / "blobs"
    blobs.mkdir()
    manifest = _write_index(blobs)
    snapshot = tmp_path / "snapshots" / "rev"
    snapshot.mkdir(parents=True)
    for name in ("manifest.json", "index.safetensors"):
        target = blobs / f"blob-{name}"
        (blobs / name).rename(target)
        (snapshot / name).symlink_to(target)

    index = FeatureIndex.load(snapshot / "manifest.json", expected_unit_id="unit-a")

    assert index.feature_ids.tolist() == [9, 3, 7]
    assert manifest.name == "manifest.json"
