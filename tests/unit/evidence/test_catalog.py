"""Feature catalog shards, cards and calibration export (``dscope.evidence.catalog``)."""

from __future__ import annotations

import io
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch
from PIL import Image
from safetensors.torch import load_file

from dscope.evidence import catalog
from dscope.evidence.catalog import (
    build_catalog_shard,
    encode_webp,
    export_calibration_dataset,
    feature_schema,
    make_feature_card,
    rank_top_evidence,
    visual_centroids,
    write_parquet_rows,
)
from dscope.hub.digest import sha256_file
from dscope.sae.base import SAEType


def test_rank_top_evidence_keeps_unique_images_and_marks_missing_support() -> None:
    maxima = torch.tensor(
        [
            [1.0, 0.0],
            [3.0, -1.0],
            [2.0, 4.0],
        ]
    )
    tokens = torch.tensor([[10, 11], [20, 21], [30, 31]], dtype=torch.int32)

    scores, images, selected_tokens, positive_counts = rank_top_evidence(maxima, tokens, top_units=2)

    assert scores.tolist() == [[3.0, 2.0], [4.0, 0.0]]
    assert images.tolist() == [[1, 2], [2, -1]]
    assert selected_tokens.tolist() == [[20, 30], [31, -1]]
    assert positive_counts.tolist() == [3, 1]


def test_visual_centroids_return_mean_and_activation_weighted_views() -> None:
    embeddings = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    mean, weighted = visual_centroids(embeddings, torch.tensor([3.0, 1.0]))

    assert torch.allclose(mean.norm(), torch.tensor(1.0))
    assert torch.allclose(weighted.norm(), torch.tensor(1.0))
    assert torch.allclose(mean, torch.tensor([2**-0.5, 2**-0.5]))
    assert weighted[0] > weighted[1]


def test_feature_card_is_fixed_grid_and_webp_decodes() -> None:
    crops = [
        Image.new("RGB", (4, 3), color=(0, 0, 0)),
        Image.new("RGB", (3, 2), color=(1, 0, 0)),
        Image.new("RGB", (4, 2), color=(2, 0, 0)),
    ]
    card = make_feature_card(crops, columns=2, rows=2)
    encoded = encode_webp(card, quality=80)

    assert card.size == (8, 6)
    with Image.open(io.BytesIO(encoded)) as decoded:
        assert decoded.size == (8, 6)
        assert decoded.format == "WEBP"
    card.close()
    for crop in crops:
        crop.close()


def test_hf_parquet_row_embeds_card_bytes(tmp_path: Path) -> None:
    card = Image.new("RGB", (8, 8), "red")
    encoded = encode_webp(card, quality=80)
    card.close()
    path = tmp_path / "features.parquet"
    write_parquet_rows(
        [
            {
                "unit_id": "unit",
                "feature_id": 3,
                "positive_image_count": 2,
                "evidence_count": 2,
                "eligible_top64": True,
                "image_ids": [0, 1],
                "token_ids": [2, 3],
                "activations": [4.0, 2.0],
                "valid_mask": [True, True],
                "card": {"bytes": encoded, "path": "feature_00003.webp"},
            }
        ],
        path,
        feature_schema(2),
    )

    from datasets import load_dataset

    row = load_dataset("parquet", data_files=str(path), split="train")[0]
    assert row["feature_id"] == 3
    assert row["card"].size == (8, 8)


def _build_shard(
    cache: Path,
    checkpoint: Path,
    output: Path,
    *,
    encoder_config: dict[str, object],
    unit_id: str,
    start: int,
    end: int,
    **overrides: Any,
) -> dict[str, Any]:
    arguments: dict[str, Any] = {
        "cache_manifest_path": cache,
        "unit_id": unit_id,
        "checkpoint_path": checkpoint,
        "expected_checkpoint_sha256": sha256_file(checkpoint),
        "output_dir": output,
        "encoder_config": encoder_config,
        "feature_start": start,
        "feature_end": end,
        "top_units": 3,
        "crop_scale": 2.0,
        "device": "cpu",
        "sae_batch_tokens": 5,
        "feature_batch_size": 4,
        "parquet_rows_per_shard": 5,
        "card_quality": 80,
    }
    arguments.update(overrides)
    return build_catalog_shard(**arguments)


@pytest.mark.parametrize("family", ["topk", "jumprelu", "vanilla_l1"])
def test_catalog_shard_supports_every_sae_family(
    family: SAEType,
    tmp_path: Path,
    activation_cache: Path,
    sae_checkpoint: Callable[[SAEType, str], Path],
    fake_visual_encoder: Any,
    fake_encoder_config: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(catalog, "build_visual_encoder", fake_visual_encoder)
    checkpoint = sae_checkpoint(family, f"toy__{family}")
    output = tmp_path / "shard"

    result = _build_shard(
        activation_cache,
        checkpoint,
        output,
        encoder_config=fake_encoder_config,
        unit_id=f"toy__{family}",
        start=2,
        end=14,
    )

    assert result["record_schema"] == "e303-feature-catalog-shard.v1"
    assert (result["feature_start"], result["feature_end"], result["dictionary_feature_count"]) == (2, 14, 16)
    assert (output / "COMPLETE.json").is_file()
    embeddings = load_file(str(output / "embeddings.safetensors"))
    evidence = load_file(str(output / "evidence.safetensors"))
    packed = load_file(str(output / "index.safetensors"))
    assert embeddings["feature_ids"].tolist() == list(range(2, 14))
    assert embeddings["embedding_activation_weighted"].dtype == torch.float16
    assert evidence["image_ids"].shape == (12, 3)
    assert int(embeddings["eligible_top64"].sum()) == result["eligible_top64_count"]
    assert packed["feature_ids"].tolist() == embeddings["feature_ids"][embeddings["eligible_top64"]].tolist()
    norms = packed["visual_embeddings"].float().norm(dim=1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=2e-3)
    assert len(result["parquet_files"]) == 3
    assert result["crop_rule"]["token_grid"] == [4, 4]


def test_catalog_shard_rejects_checkpoint_mismatch(
    tmp_path: Path,
    activation_cache: Path,
    sae_checkpoint: Callable[[SAEType, str], Path],
    fake_encoder_config: dict[str, object],
) -> None:
    checkpoint = sae_checkpoint("topk", "toy")
    common = {"encoder_config": fake_encoder_config, "start": 0, "end": 4}
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        _build_shard(
            activation_cache, checkpoint, tmp_path / "shard", unit_id="toy", expected_checkpoint_sha256="x", **common
        )
    with pytest.raises(ValueError, match="unit ID mismatch"):
        _build_shard(activation_cache, checkpoint, tmp_path / "other", unit_id="other", **common)


def test_export_calibration_dataset_packages_cache_images(tmp_path: Path, activation_cache: Path) -> None:
    result = export_calibration_dataset(
        cache_manifest_path=activation_cache, output_dir=tmp_path / "calibration", rows_per_shard=4
    )

    assert result["files"] == ["calibration-00000.parquet", "calibration-00001.parquet", "calibration-00002.parquet"]
    assert result["image_count"] == 10
    assert json.loads((tmp_path / "calibration" / "calibration.json").read_text())["environment_id"] == "toy_env"

    from datasets import load_dataset

    rows = load_dataset("parquet", data_files=str(tmp_path / "calibration" / "*.parquet"), split="train")
    assert rows[0]["prompt_id"] == "p0"
    assert rows[9]["seed"] == 101
