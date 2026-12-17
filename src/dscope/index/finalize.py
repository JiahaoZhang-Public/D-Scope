"""Merge the feature-range catalog shards of one SAE unit into a loadable catalog and feature index.

``finalize_catalog_unit`` concatenates the shards written by
``dscope.evidence.catalog.build_catalog_shard`` (which must be contiguous,
non-overlapping and cover the whole dictionary), copies their Parquet feature
cards, writes the unit's ``FeatureIndex`` manifest over the packed
activation-weighted centroids of the eligible features, verifies it by loading
it, and writes ``catalog.json``. It lives in the index layer because it
produces and verifies a ``FeatureIndex``; ``dscope evidence finalize`` runs it.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file

from dscope.evidence.catalog import CATALOG_SCHEMA
from dscope.hub.digest import sha256_file
from dscope.index.index import INDEX_SCHEMA, FeatureIndex

__all__ = ["finalize_catalog_unit"]


def finalize_catalog_unit(
    *,
    shard_dirs: Sequence[str | Path],
    output_dir: str | Path,
) -> dict[str, Any]:
    """Merge non-overlapping feature-range shards into one loadable unit."""
    if not shard_dirs:
        raise ValueError("at least one catalog shard is required")
    shards = []
    for value in shard_dirs:
        path = Path(value).expanduser().resolve()
        if not (path / "COMPLETE.json").is_file():
            raise RuntimeError(f"catalog shard is incomplete: {path}")
        manifest = json.loads((path / "catalog_shard.json").read_text())
        shards.append((path, manifest))
    shards.sort(key=lambda item: int(item[1]["feature_start"]))
    unit_ids = {manifest["unit_id"] for _, manifest in shards}
    checkpoint_ids = {manifest["checkpoint_sha256"] for _, manifest in shards}
    if len(unit_ids) != 1 or len(checkpoint_ids) != 1:
        raise ValueError("catalog shards must belong to one checkpoint-bound unit")
    dictionary_size = int(shards[0][1]["dictionary_feature_count"])
    cursor = 0
    for _, manifest in shards:
        if int(manifest["feature_start"]) != cursor:
            raise ValueError("catalog shards must be contiguous and non-overlapping")
        cursor = int(manifest["feature_end"])
    if cursor != dictionary_size:
        raise ValueError("catalog shards do not cover the full dictionary")

    output = Path(output_dir).expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"catalog unit output is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    embedding_parts = [load_file(str(path / "embeddings.safetensors"), device="cpu") for path, _ in shards]
    evidence_parts = [load_file(str(path / "evidence.safetensors"), device="cpu") for path, _ in shards]
    index_parts = [load_file(str(path / "index.safetensors"), device="cpu") for path, _ in shards]
    save_file(
        {key: torch.cat([part[key] for part in embedding_parts]).contiguous() for key in embedding_parts[0]},
        str(output / "embeddings.safetensors"),
    )
    save_file(
        {key: torch.cat([part[key] for part in evidence_parts]).contiguous() for key in evidence_parts[0]},
        str(output / "evidence.safetensors"),
    )
    save_file(
        {key: torch.cat([part[key] for part in index_parts]).contiguous() for key in index_parts[0]},
        str(output / "index.safetensors"),
    )
    parquet_output = output / "data" / "features"
    parquet_output.mkdir(parents=True)
    parquet_index = 0
    for path, manifest in shards:
        for relative in manifest["parquet_files"]:
            shutil.copy2(path / relative, parquet_output / f"features-{parquet_index:05d}.parquet")
            parquet_index += 1

    unit_id = next(iter(unit_ids))
    checkpoint_sha256 = next(iter(checkpoint_ids))
    first = shards[0][1]
    packed = load_file(str(output / "index.safetensors"), device="cpu")
    index_manifest = {
        "record_schema": INDEX_SCHEMA,
        "unit_id": unit_id,
        "checkpoint_sha256": checkpoint_sha256,
        "encoder": {
            "model": first["encoder"]["model"],
            "revision": first["encoder"]["revision"],
            "precision": first["encoder"]["precision"],
        },
        "payload": {
            "path": "index.safetensors",
            "sha256": sha256_file(output / "index.safetensors"),
            "feature_ids_tensor": "feature_ids",
            "embedding_tensor": "visual_embeddings",
        },
        "evidence": {
            "activation_cache_manifest_sha256": first["activation_cache_manifest_sha256"],
            "prompt_ids_sha256": first["prompt_ids_sha256"],
            "top_unique_images": first["top_unique_images"],
            "eligible_feature_count": int(packed["feature_ids"].numel()),
            "dictionary_feature_count": dictionary_size,
            "crop_rule": first["crop_rule"],
            "centroid": "positive-activation-weighted mean of L2-normalized patch embeddings",
        },
    }
    (output / "manifest.json").write_text(json.dumps(index_manifest, indent=2, sort_keys=True) + "\n")
    verified = FeatureIndex.load(
        output / "manifest.json",
        expected_unit_id=unit_id,
        expected_checkpoint_sha256=checkpoint_sha256,
    )
    catalog = {
        "record_schema": CATALOG_SCHEMA,
        "unit_id": unit_id,
        "checkpoint_sha256": checkpoint_sha256,
        "dictionary_feature_count": dictionary_size,
        "features_with_evidence": sum(int(manifest["features_with_evidence"]) for _, manifest in shards),
        "eligible_top64_count": int(verified.feature_ids.numel()),
        "encoder": first["encoder"],
        "crop_rule": first["crop_rule"],
        "card": first["card"],
        "files": {
            "features": "data/features/*.parquet",
            "embeddings": "embeddings.safetensors",
            "evidence": "evidence.safetensors",
            "retrieval_index": "index.safetensors",
        },
    }
    (output / "catalog.json").write_text(json.dumps(catalog, indent=2, sort_keys=True) + "\n")
    (output / "COMPLETE.json").write_text(
        json.dumps(
            {
                "record_schema": "e303-feature-catalog-complete.v1",
                "unit_id": unit_id,
                "feature_count": dictionary_size,
                "eligible_top64_count": int(verified.feature_ids.numel()),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    return catalog
