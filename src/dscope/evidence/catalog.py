"""Feature catalog (paper Sec. 3.1): per-feature top unique-image evidence, feature cards and visual centroids.

``build_catalog_shard`` runs one SAE over a shared activation cache
(``dscope.evidence.cache``) for a contiguous feature range: it keeps each
feature's best token per image, ranks the top unique images, crops and encodes
the token-centred patches with SigLIP 2 (``dscope.evidence.encoders``), and
writes feature cards (WebP, 8 x 8 grid) in Hugging Face ``datasets`` Parquet
shards, mean and activation-weighted visual centroids, the raw evidence, and
the packed retrieval payload of the eligible features. Shards of one unit are
merged into a loadable feature index by ``dscope.index.finalize``.
``export_calibration_dataset`` packages the cache images and prompts as Parquet.

The ``record_schema`` values and the Parquet and safetensors field names
(including ``eligible_top64``) are the on-disk format of published catalogs and
are kept unchanged.
"""

from __future__ import annotations

import gc
import io
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import torch
from PIL import Image
from safetensors.torch import load_file, save_file
from torch import Tensor
from torch.nn import functional

from dscope.evaluate.coherence import VisualEncoderConfig, build_visual_encoder, crop_rule_metadata
from dscope.evaluate.crops import crop_token_patch
from dscope.evaluate.report import model_space_input, move_normalizer
from dscope.evidence.cache import ImageCache, load_cache_manifest
from dscope.hub.digest import sha256_file
from dscope.sae.checkpoint import load_checkpoint

__all__ = [
    "CATALOG_SCHEMA",
    "CATALOG_SHARD_SCHEMA",
    "build_catalog_shard",
    "calibration_schema",
    "encode_webp",
    "export_calibration_dataset",
    "feature_schema",
    "make_feature_card",
    "rank_top_evidence",
    "visual_centroids",
    "write_parquet_rows",
]

CATALOG_SHARD_SCHEMA = "e303-feature-catalog-shard.v1"
CATALOG_SCHEMA = "e303-feature-catalog.v1"


def rank_top_evidence(
    maxima: Tensor,
    token_indices: Tensor,
    *,
    top_units: int,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Rank one best token per image and retain positive unique-image evidence.

    Returns ``(scores, image_indices, token_indices, positive_counts)``; the
    first three are ``[features, top_units]`` with unsupported slots set to
    score 0 and index -1.
    """
    if maxima.ndim != 2 or token_indices.shape != maxima.shape:
        raise ValueError("maxima and token indices must be matching [images, features]")
    if not 1 < top_units <= maxima.shape[0]:
        raise ValueError("top_units must be in [2, image_count]")
    positive_counts = (maxima > 0).sum(dim=0)
    order = torch.argsort(maxima, dim=0, descending=True, stable=True)[:top_units].transpose(0, 1)
    scores = maxima.gather(0, order.transpose(0, 1)).transpose(0, 1)
    tokens = token_indices.gather(0, order.transpose(0, 1)).transpose(0, 1)
    valid = scores > 0
    images = order.masked_fill(~valid, -1)
    tokens = tokens.masked_fill(~valid, -1)
    scores = scores.masked_fill(~valid, 0)
    return scores, images, tokens, positive_counts


def visual_centroids(embeddings: Tensor, activations: Tensor) -> tuple[Tensor, Tensor]:
    """Return normalized unweighted and activation-weighted visual centroids."""
    if embeddings.ndim != 2 or activations.shape != embeddings.shape[:1]:
        raise ValueError("embeddings must be [evidence, dim] and activations [evidence]")
    normalized = functional.normalize(embeddings.float(), dim=-1)
    mean = functional.normalize(normalized.mean(dim=0), dim=0)
    weights = activations.float().clamp_min(0)
    if float(weights.sum()) <= 0:
        raise ValueError("activation-weighted centroid requires positive activation mass")
    weighted = functional.normalize((normalized * (weights / weights.sum()).unsqueeze(1)).sum(dim=0), dim=0)
    return mean, weighted


def make_feature_card(crops: Sequence[Image.Image], *, columns: int = 8, rows: int = 8) -> Image.Image:
    """Compose a fixed grid, leaving unsupported cells white."""
    if not crops:
        raise ValueError("feature card requires at least one crop")
    if columns <= 0 or rows <= 0 or len(crops) > columns * rows:
        raise ValueError("invalid feature-card grid")
    width = max(crop.width for crop in crops)
    height = max(crop.height for crop in crops)
    card = Image.new("RGB", (columns * width, rows * height), color="white")
    for index, crop in enumerate(crops):
        tile_x = (index % columns) * width
        tile_y = (index // columns) * height
        card.paste(crop, (tile_x + (width - crop.width) // 2, tile_y + (height - crop.height) // 2))
    return card


def encode_webp(image: Image.Image, *, quality: int) -> bytes:
    """Encode one card without creating a loose intermediate file."""
    if not 1 <= quality <= 100:
        raise ValueError("WebP quality must be in [1, 100]")
    output = io.BytesIO()
    image.save(output, format="WEBP", quality=quality, method=4)
    return output.getvalue()


def feature_schema(top_units: int) -> Any:
    """Return the ``datasets.Features`` of one catalog feature row."""
    from datasets import Features, Value
    from datasets import Image as DatasetImage
    from datasets import Sequence as DatasetSequence

    return Features(
        {
            "unit_id": Value("string"),
            "feature_id": Value("int32"),
            "positive_image_count": Value("int32"),
            "evidence_count": Value("int16"),
            "eligible_top64": Value("bool"),
            "image_ids": DatasetSequence(Value("int32"), length=top_units),
            "token_ids": DatasetSequence(Value("int32"), length=top_units),
            "activations": DatasetSequence(Value("float32"), length=top_units),
            "valid_mask": DatasetSequence(Value("bool"), length=top_units),
            "card": DatasetImage(),
        }
    )


def calibration_schema() -> Any:
    """Return the ``datasets.Features`` of one calibration image row."""
    from datasets import Features, Value
    from datasets import Image as DatasetImage

    return Features(
        {
            "image_id": Value("int32"),
            "prompt_id": Value("string"),
            "prompt": Value("string"),
            "seed": Value("int64"),
            "image": DatasetImage(),
        }
    )


def write_parquet_rows(rows: list[dict[str, Any]], path: Path, features: Any) -> None:
    """Write rows as one Parquet file with the given ``datasets.Features``."""
    from datasets import Dataset

    path.parent.mkdir(parents=True, exist_ok=True)
    Dataset.from_list(rows, features=features).to_parquet(str(path))


@torch.inference_mode()
def build_catalog_shard(
    *,
    cache_manifest_path: str | Path,
    unit_id: str,
    checkpoint_path: str | Path,
    expected_checkpoint_sha256: str,
    output_dir: str | Path,
    encoder_config: Mapping[str, Any],
    feature_start: int,
    feature_end: int,
    top_units: int,
    crop_scale: float,
    device: str,
    sae_batch_tokens: int,
    feature_batch_size: int,
    parquet_rows_per_shard: int,
    card_quality: int,
) -> dict[str, Any]:
    """Build one feature-range shard without repeating DiT generation."""
    manifest_path, cache = load_cache_manifest(cache_manifest_path)
    cache_root = manifest_path.parent
    checkpoint = Path(checkpoint_path).expanduser().resolve()
    if sha256_file(checkpoint) != expected_checkpoint_sha256:
        raise ValueError("SAE checkpoint SHA256 mismatch")
    output = Path(output_dir).expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"catalog shard output is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)

    torch_device = torch.device(device)
    bundle = load_checkpoint(checkpoint, map_location="cpu")
    if bundle.metadata.get("unit_id") != unit_id:
        raise ValueError("SAE checkpoint unit ID mismatch")
    dictionary_size = int(bundle.sae.config.n_features)
    if not 0 <= feature_start < feature_end <= dictionary_size:
        raise ValueError("feature range must lie within the SAE dictionary")
    range_size = feature_end - feature_start
    # ``train(False)`` puts the module in inference mode (identical to the ``eval`` method).
    bundle.sae.to(torch_device).train(False)
    move_normalizer(bundle, torch_device)

    image_count = int(cache["image_count"])
    token_count, hidden = (int(value) for value in cache["activation_shape_per_image"])
    if hidden != bundle.sae.config.input_dim:
        raise ValueError("cache hidden width does not match SAE input width")
    maxima = torch.full((image_count, range_size), -torch.inf, dtype=torch.float32)
    token_indices = torch.zeros((image_count, range_size), dtype=torch.int32)
    for shard in cache["shards"]:
        shard_path = cache_root / str(shard["path"])
        if sha256_file(shard_path) != shard["sha256"]:
            raise ValueError(f"activation shard checksum mismatch: {shard_path}")
        raw_batch = load_file(str(shard_path), device="cpu")["activations"]
        sample_start = int(shard["start"])
        for offset in range(raw_batch.shape[0]):
            raw = raw_batch[offset].to(torch_device)
            image_max = torch.full((range_size,), -torch.inf, device=torch_device, dtype=torch.float32)
            image_tokens = torch.zeros((range_size,), device=torch_device, dtype=torch.long)
            for token_start in range(0, token_count, sae_batch_tokens):
                token_end = min(token_count, token_start + sae_batch_tokens)
                model_input = model_space_input(bundle.normalizer, raw[token_start:token_end])
                with torch.autocast(
                    device_type=torch_device.type,
                    dtype=torch.bfloat16,
                    enabled=torch_device.type == "cuda",
                ):
                    acts = bundle.sae(model_input).acts[:, feature_start:feature_end]
                values, local_tokens = acts.float().max(dim=0)
                better = values > image_max
                image_max[better] = values[better]
                image_tokens[better] = local_tokens[better] + token_start
                del model_input, acts, values, local_tokens
            maxima[sample_start + offset] = image_max.cpu()
            token_indices[sample_start + offset] = image_tokens.to(dtype=torch.int32).cpu()
        del raw_batch

    evidence_scores, evidence_images, evidence_tokens, positive_counts = rank_top_evidence(
        maxima,
        token_indices,
        top_units=top_units,
    )
    del maxima, token_indices
    evidence_valid = evidence_scores > 0
    evidence_counts = evidence_valid.sum(dim=1)
    eligible = evidence_counts == top_units

    bundle.sae.to("cpu")
    del bundle
    gc.collect()
    if torch_device.type == "cuda":
        torch.cuda.empty_cache()

    visual_config = VisualEncoderConfig.from_mapping(encoder_config)
    encoder = build_visual_encoder(visual_config)
    image_rows = {int(row["sample_index"]): row for row in cache["images"]}
    token_grid = tuple(int(value) for value in cache["token_grid"])
    image_cache = ImageCache(cache_root)
    embedding_dim: int | None = None
    mean_embeddings: Tensor | None = None
    weighted_embeddings: Tensor | None = None
    embedding_valid = evidence_counts > 0
    parquet_rows: list[dict[str, Any]] = []
    parquet_paths: list[str] = []
    parquet_index = 0
    schema = feature_schema(top_units)

    def flush_rows() -> None:
        nonlocal parquet_index
        if not parquet_rows:
            return
        relative = Path("features") / f"features-{parquet_index:05d}.parquet"
        write_parquet_rows(parquet_rows, output / relative, schema)
        parquet_paths.append(relative.as_posix())
        parquet_rows.clear()
        parquet_index += 1

    try:
        for start in range(0, range_size, feature_batch_size):
            stop = min(range_size, start + feature_batch_size)
            for local_feature in range(start, stop):
                count = int(evidence_counts[local_feature])
                crops: list[Image.Image] = []
                if count:
                    for rank in range(count):
                        image_index = int(evidence_images[local_feature, rank])
                        token_index = int(evidence_tokens[local_feature, rank])
                        image_row = image_rows[image_index]
                        crops.append(
                            crop_token_patch(
                                image_cache.get(image_index, str(image_row["image_path"])),
                                token_index,
                                grid_shape=cast(tuple[int, int], token_grid),
                                crop_scale=crop_scale,
                            ).convert("RGB")
                        )
                card_bytes: bytes | None = None
                if crops:
                    patch_embeddings = encoder.encode_images(crops)
                    if embedding_dim is None:
                        embedding_dim = int(patch_embeddings.shape[1])
                        mean_embeddings = torch.zeros((range_size, embedding_dim), dtype=torch.float16)
                        weighted_embeddings = torch.zeros((range_size, embedding_dim), dtype=torch.float16)
                    assert mean_embeddings is not None and weighted_embeddings is not None
                    mean, weighted = visual_centroids(
                        patch_embeddings,
                        evidence_scores[local_feature, :count],
                    )
                    mean_embeddings[local_feature] = mean.to(dtype=torch.float16).cpu()
                    weighted_embeddings[local_feature] = weighted.to(dtype=torch.float16).cpu()
                    card = make_feature_card(crops)
                    card_bytes = encode_webp(card, quality=card_quality)
                    card.close()
                    del patch_embeddings, mean, weighted
                for crop in crops:
                    crop.close()
                feature_id = feature_start + local_feature
                parquet_rows.append(
                    {
                        "unit_id": unit_id,
                        "feature_id": feature_id,
                        "positive_image_count": int(positive_counts[local_feature]),
                        "evidence_count": count,
                        "eligible_top64": bool(eligible[local_feature]),
                        "image_ids": evidence_images[local_feature].to(dtype=torch.int32).tolist(),
                        "token_ids": evidence_tokens[local_feature].to(dtype=torch.int32).tolist(),
                        "activations": evidence_scores[local_feature].tolist(),
                        "valid_mask": evidence_valid[local_feature].tolist(),
                        "card": None
                        if card_bytes is None
                        else {"bytes": card_bytes, "path": f"feature_{feature_id:05d}.webp"},
                    }
                )
                if len(parquet_rows) >= parquet_rows_per_shard:
                    flush_rows()
        flush_rows()
    finally:
        image_cache.close()

    if embedding_dim is None:
        first_image = image_rows[min(image_rows)]
        with Image.open(cache_root / str(first_image["image_path"])) as image:
            probe = crop_token_patch(
                image.convert("RGB"),
                0,
                grid_shape=cast(tuple[int, int], token_grid),
                crop_scale=crop_scale,
            )
        try:
            embedding_dim = int(encoder.encode_images([probe]).shape[1])
        finally:
            probe.close()
        mean_embeddings = torch.zeros((range_size, embedding_dim), dtype=torch.float16)
        weighted_embeddings = torch.zeros((range_size, embedding_dim), dtype=torch.float16)
    assert mean_embeddings is not None and weighted_embeddings is not None
    feature_ids = torch.arange(feature_start, feature_end, dtype=torch.int64)
    save_file(
        {
            "feature_ids": feature_ids,
            "embedding_mean": mean_embeddings.contiguous(),
            "embedding_activation_weighted": weighted_embeddings.contiguous(),
            "embedding_valid": embedding_valid.to(dtype=torch.bool).contiguous(),
            "eligible_top64": eligible.to(dtype=torch.bool).contiguous(),
            "evidence_count": evidence_counts.to(dtype=torch.int16).contiguous(),
        },
        str(output / "embeddings.safetensors"),
    )
    save_file(
        {
            "feature_ids": feature_ids,
            "image_ids": evidence_images.to(dtype=torch.int32).contiguous(),
            "token_ids": evidence_tokens.to(dtype=torch.int32).contiguous(),
            "activations": evidence_scores.to(dtype=torch.float16).contiguous(),
            "valid_mask": evidence_valid.to(dtype=torch.bool).contiguous(),
            "positive_image_count": positive_counts.to(dtype=torch.int32).contiguous(),
        },
        str(output / "evidence.safetensors"),
    )
    packed_ids = feature_ids[eligible]
    packed_embeddings = weighted_embeddings[eligible]
    save_file(
        {
            "feature_ids": packed_ids.contiguous(),
            "visual_embeddings": packed_embeddings.contiguous(),
        },
        str(output / "index.safetensors"),
    )
    result = {
        "record_schema": CATALOG_SHARD_SCHEMA,
        "unit_id": unit_id,
        "checkpoint_sha256": expected_checkpoint_sha256,
        "feature_start": feature_start,
        "feature_end": feature_end,
        "dictionary_feature_count": dictionary_size,
        "features_with_evidence": int(embedding_valid.sum()),
        "eligible_top64_count": int(eligible.sum()),
        "top_unique_images": top_units,
        "encoder": {
            "model": visual_config.model_name,
            "revision": visual_config.revision,
            "precision": visual_config.precision,
            "embedding_dim": embedding_dim,
        },
        "activation_cache_manifest": str(manifest_path),
        "activation_cache_manifest_sha256": sha256_file(manifest_path),
        "prompt_ids_sha256": cache["prompt_ids_sha256"],
        "crop_rule": crop_rule_metadata(token_grid=cast(tuple[int, int], token_grid), crop_scale=crop_scale),
        "card": {"format": "webp", "quality": card_quality, "grid": [8, 8]},
        "parquet_files": parquet_paths,
    }
    (output / "catalog_shard.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    (output / "COMPLETE.json").write_text(
        json.dumps(
            {
                "record_schema": "e303-feature-catalog-shard-complete.v1",
                "unit_id": unit_id,
                "feature_start": feature_start,
                "feature_end": feature_end,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    return result


def export_calibration_dataset(
    *,
    cache_manifest_path: str | Path,
    output_dir: str | Path,
    rows_per_shard: int,
) -> dict[str, Any]:
    """Package calibration images and prompt metadata as HF-ready Parquet."""
    manifest_path, cache = load_cache_manifest(cache_manifest_path)
    cache_root = manifest_path.parent
    output = Path(output_dir).expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"calibration output is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    schema = calibration_schema()
    rows: list[dict[str, Any]] = []
    files = []
    shard_index = 0
    for image_row in cache["images"]:
        image_path = cache_root / str(image_row["image_path"])
        rows.append(
            {
                "image_id": int(image_row["sample_index"]),
                "prompt_id": str(image_row["prompt_id"]),
                "prompt": str(image_row["prompt"]),
                "seed": int(image_row["generation_seed"]),
                "image": {"bytes": image_path.read_bytes(), "path": image_path.name},
            }
        )
        if len(rows) >= rows_per_shard:
            path = output / f"calibration-{shard_index:05d}.parquet"
            write_parquet_rows(rows, path, schema)
            files.append(path.name)
            rows.clear()
            shard_index += 1
    if rows:
        path = output / f"calibration-{shard_index:05d}.parquet"
        write_parquet_rows(rows, path, schema)
        files.append(path.name)
    result = {
        "record_schema": "e303-calibration-dataset.v1",
        "source_manifest": str(manifest_path),
        "image_count": int(cache["image_count"]),
        "environment_id": cache["environment_id"],
        "files": files,
    }
    (output / "calibration.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result
