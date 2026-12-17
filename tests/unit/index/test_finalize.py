"""Merging catalog shards into a unit catalog and feature index (``dscope.index.finalize``)."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import load_file, save_file

from dscope.evidence import catalog
from dscope.hub.digest import sha256_file
from dscope.index.finalize import finalize_catalog_unit
from dscope.index.index import FeatureIndex
from dscope.sae.base import SAEType


def _write_catalog_shard(path: Path, start: int, end: int) -> None:
    path.mkdir()
    feature_ids = torch.arange(start, end, dtype=torch.int64)
    count = end - start
    normalized = torch.tensor([[1.0, 0.0]], dtype=torch.float16).expand(count, -1).contiguous()
    save_file(
        {
            "feature_ids": feature_ids,
            "embedding_mean": normalized,
            "embedding_activation_weighted": normalized.clone(),
            "embedding_valid": torch.ones(count, dtype=torch.bool),
            "eligible_top64": torch.ones(count, dtype=torch.bool),
            "evidence_count": torch.full((count,), 2, dtype=torch.int16),
        },
        str(path / "embeddings.safetensors"),
    )
    save_file(
        {
            "feature_ids": feature_ids,
            "image_ids": torch.zeros(count, 2, dtype=torch.int32),
            "token_ids": torch.zeros(count, 2, dtype=torch.int32),
            "activations": torch.ones(count, 2, dtype=torch.float16),
            "valid_mask": torch.ones(count, 2, dtype=torch.bool),
            "positive_image_count": torch.full((count,), 2, dtype=torch.int32),
        },
        str(path / "evidence.safetensors"),
    )
    save_file(
        {
            "feature_ids": feature_ids,
            "visual_embeddings": normalized,
        },
        str(path / "index.safetensors"),
    )
    features = path / "features"
    features.mkdir()
    (features / "features-00000.parquet").write_bytes(b"parquet")
    manifest = {
        "record_schema": "e303-feature-catalog-shard.v1",
        "unit_id": "unit",
        "checkpoint_sha256": "checkpoint",
        "feature_start": start,
        "feature_end": end,
        "dictionary_feature_count": 4,
        "features_with_evidence": count,
        "eligible_top64_count": count,
        "top_unique_images": 2,
        "encoder": {"model": "encoder", "revision": "revision", "precision": "bf16", "embedding_dim": 2},
        "activation_cache_manifest_sha256": "cache",
        "prompt_ids_sha256": "prompts",
        "crop_rule": {"token_grid": [1, 1]},
        "card": {"format": "webp", "quality": 80, "grid": [8, 8]},
        "parquet_files": ["features/features-00000.parquet"],
    }
    (path / "catalog_shard.json").write_text(json.dumps(manifest))
    (path / "COMPLETE.json").write_text("{}")


def test_finalize_catalog_unit_merges_contiguous_ranges(tmp_path: Path) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"
    _write_catalog_shard(first, 0, 2)
    _write_catalog_shard(second, 2, 4)

    result = finalize_catalog_unit(shard_dirs=[second, first], output_dir=tmp_path / "unit")

    assert result["dictionary_feature_count"] == 4
    assert result["eligible_top64_count"] == 4
    embeddings = load_file(str(tmp_path / "unit" / "embeddings.safetensors"))
    assert embeddings["feature_ids"].tolist() == [0, 1, 2, 3]
    assert len(list((tmp_path / "unit" / "data" / "features").glob("*.parquet"))) == 2


def test_finalize_catalog_unit_rejects_gaps(tmp_path: Path) -> None:
    _write_catalog_shard(tmp_path / "first", 0, 2)
    with pytest.raises(ValueError, match="do not cover the full dictionary"):
        finalize_catalog_unit(shard_dirs=[tmp_path / "first"], output_dir=tmp_path / "unit")
    _write_catalog_shard(tmp_path / "late", 3, 4)
    with pytest.raises(ValueError, match="contiguous"):
        finalize_catalog_unit(shard_dirs=[tmp_path / "first", tmp_path / "late"], output_dir=tmp_path / "unit")


def test_catalog_shards_finalize_into_a_loadable_index(
    tmp_path: Path,
    activation_cache: Path,
    sae_checkpoint: Callable[[SAEType, str], Path],
    fake_visual_encoder: Any,
    fake_encoder_config: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(catalog, "build_visual_encoder", fake_visual_encoder)
    checkpoint = sae_checkpoint("topk", "toy")
    shards = []
    for start, end in ((0, 7), (7, 16)):
        shard = tmp_path / f"shard_{start}"
        catalog.build_catalog_shard(
            cache_manifest_path=activation_cache,
            unit_id="toy",
            checkpoint_path=checkpoint,
            expected_checkpoint_sha256=sha256_file(checkpoint),
            output_dir=shard,
            encoder_config=fake_encoder_config,
            feature_start=start,
            feature_end=end,
            top_units=3,
            crop_scale=2.0,
            device="cpu",
            sae_batch_tokens=16,
            feature_batch_size=4,
            parquet_rows_per_shard=8,
            card_quality=80,
        )
        shards.append(shard)

    result = finalize_catalog_unit(shard_dirs=shards, output_dir=tmp_path / "unit")

    index = FeatureIndex.load(tmp_path / "unit" / "manifest.json", expected_checkpoint_sha256=sha256_file(checkpoint))
    assert result["eligible_top64_count"] == index.feature_ids.numel()
    assert result["files"]["retrieval_index"] == "index.safetensors"
    assert index.evidence_count == 3
    assert json.loads((tmp_path / "unit" / "COMPLETE.json").read_text())["feature_count"] == 16
