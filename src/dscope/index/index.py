"""``FeatureIndex``: a validated visual-centroid index bound to exactly one SAE checkpoint.

An index is a JSON manifest (``record_schema`` ``e303-feature-index.v1``, the
on-disk format identifier of existing indexes, kept unchanged) that names the
SAE unit, the checkpoint SHA-256, the text/visual encoder and revision, and a
safetensors payload of feature IDs and L2-normalised visual centroids. Loading
verifies every digest and the tensor invariants. Text-to-feature matching
against a loaded index lives in ``dscope.retrieval.match``.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from dscope.hub.digest import sha256_file

__all__ = ["INDEX_SCHEMA", "FeatureIndex", "sha256_file"]

INDEX_SCHEMA = "e303-feature-index.v1"


def _mapping(value: object, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping")
    return value


def _required_text(value: Mapping[str, Any], key: str) -> str:
    text = str(value.get(key, "")).strip()
    if not text:
        raise ValueError(f"feature-index manifest requires {key}")
    return text


@dataclass(frozen=True)
class FeatureIndex:
    """Validated visual-centroid index bound to exactly one SAE checkpoint."""

    unit_id: str
    checkpoint_sha256: str
    encoder_model: str
    encoder_revision: str
    manifest_sha256: str
    feature_ids: Tensor
    embeddings: Tensor
    evidence_count: int | None = None
    embedding_variant: str = "visual centroid"

    @classmethod
    def load(
        cls,
        manifest_path: str | Path,
        *,
        expected_unit_id: str | None = None,
        expected_checkpoint_sha256: str | None = None,
        expected_manifest_sha256: str | None = None,
    ) -> FeatureIndex:
        """Load and verify a local manifest plus its Safetensors payload."""
        # abspath, not resolve: in a Hugging Face cache the manifest is a symlink into blobs/, and the
        # payload must be looked up next to the link, in the snapshot directory.
        manifest_path = Path(os.path.abspath(Path(manifest_path).expanduser()))
        manifest_sha256 = sha256_file(manifest_path)
        if expected_manifest_sha256 and manifest_sha256 != expected_manifest_sha256:
            raise ValueError("feature-index manifest SHA256 does not match the unit registry")
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise TypeError("feature-index manifest must be a JSON object")
        if raw.get("record_schema") != INDEX_SCHEMA:
            raise ValueError(f"unsupported feature-index schema: {raw.get('record_schema')!r}")

        unit_id = _required_text(raw, "unit_id")
        checkpoint_sha256 = _required_text(raw, "checkpoint_sha256")
        if expected_unit_id and unit_id != expected_unit_id:
            raise ValueError("feature index is bound to a different SAE unit")
        if expected_checkpoint_sha256 and checkpoint_sha256 != expected_checkpoint_sha256:
            raise ValueError("feature index is bound to a different SAE checkpoint")

        encoder = _mapping(raw.get("encoder"), "encoder")
        payload = _mapping(raw.get("payload"), "payload")
        payload_path = manifest_path.parent / _required_text(payload, "path")
        payload_sha256 = _required_text(payload, "sha256")
        if sha256_file(payload_path) != payload_sha256:
            raise ValueError("feature-index payload SHA256 mismatch")

        from safetensors.torch import load_file

        tensors = load_file(str(payload_path), device="cpu")
        feature_ids = tensors.get(str(payload.get("feature_ids_tensor", "feature_ids")))
        embeddings = tensors.get(str(payload.get("embedding_tensor", "visual_embeddings")))
        if feature_ids is None or embeddings is None:
            raise KeyError("feature-index payload is missing feature IDs or visual embeddings")
        feature_ids = feature_ids.to(dtype=torch.int64).reshape(-1)
        embeddings = embeddings.float()
        cls._validate_tensors(feature_ids, embeddings)
        evidence = raw.get("evidence")
        evidence_count = None
        embedding_variant = "visual centroid"
        if isinstance(evidence, Mapping):
            if evidence.get("top_unique_images") is not None:
                evidence_count = int(evidence["top_unique_images"])
            if evidence.get("centroid") is not None:
                embedding_variant = str(evidence["centroid"])
        return cls(
            unit_id=unit_id,
            checkpoint_sha256=checkpoint_sha256,
            encoder_model=_required_text(encoder, "model"),
            encoder_revision=_required_text(encoder, "revision"),
            manifest_sha256=manifest_sha256,
            feature_ids=feature_ids,
            embeddings=embeddings,
            evidence_count=evidence_count,
            embedding_variant=embedding_variant,
        )

    @staticmethod
    def _validate_tensors(feature_ids: Tensor, embeddings: Tensor) -> None:
        if embeddings.ndim != 2 or embeddings.shape[0] == 0 or embeddings.shape[1] == 0:
            raise ValueError("feature-index embeddings must be a non-empty matrix")
        if feature_ids.shape != (embeddings.shape[0],):
            raise ValueError("feature IDs must have one row per embedding")
        if int(feature_ids.min()) < 0 or len(set(feature_ids.tolist())) != feature_ids.numel():
            raise ValueError("feature IDs must be unique non-negative integers")
        if not bool(torch.isfinite(embeddings).all()):
            raise ValueError("feature-index embeddings contain non-finite values")
        norms = embeddings.norm(dim=1)
        if not bool(torch.allclose(norms, torch.ones_like(norms), atol=2e-3, rtol=2e-3)):
            raise ValueError("feature-index embeddings must be L2-normalized")
