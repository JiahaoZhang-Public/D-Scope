"""Build a checkpoint-bound visual-centroid feature index (paper Sec. 3.2) from a shared activation cache.

``build_feature_index`` runs one SAE over the cache (``dscope.evidence.cache``),
keeps each feature's best token per image, selects the features with at least
``top_units`` positive images (``dscope.evidence.tracking.stable_top_evidence``),
encodes their token-centred crops with SigLIP 2 and stores the
positive-activation-weighted mean of the L2-normalised crop embeddings
(``activation_weighted_centroids``) as float16. The result is verified by
loading it back as a ``FeatureIndex``.
"""

from __future__ import annotations

import gc
from collections.abc import Mapping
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
from dscope.evidence.tracking import stable_top_evidence
from dscope.hub.digest import sha256_file
from dscope.index.index import INDEX_SCHEMA, FeatureIndex
from dscope.sae.checkpoint import load_checkpoint
from dscope.train.io import write_json

__all__ = ["activation_weighted_centroids", "build_feature_index", "bundle_feature_count"]


def activation_weighted_centroids(embeddings: Tensor, activations: Tensor) -> Tensor:
    """Fuse normalized top-patch embeddings into normalized feature centroids."""
    if embeddings.ndim != 3 or activations.shape != embeddings.shape[:2]:
        raise ValueError("embeddings and activations must be [features, evidence, dim] and [features, evidence]")
    normalized = functional.normalize(embeddings.float(), dim=-1)
    weights = activations.float().clamp_min(0)
    totals = weights.sum(dim=1, keepdim=True)
    if bool((totals <= 0).any()):
        raise ValueError("every centroid requires positive activation mass")
    weights = weights / totals
    return functional.normalize((weights.unsqueeze(-1) * normalized).sum(dim=1), dim=-1)


@torch.inference_mode()
def build_feature_index(
    *,
    cache_manifest_path: str | Path,
    unit_id: str,
    checkpoint_path: str | Path,
    expected_checkpoint_sha256: str,
    output_dir: str | Path,
    encoder_config: Mapping[str, Any],
    top_units: int,
    crop_scale: float,
    device: str,
    sae_batch_tokens: int,
    feature_batch_size: int,
    max_features: int | None = None,
) -> dict[str, Any]:
    """Build one immutable SigLIP visual-centroid index from a shared cache."""
    manifest_path, cache = load_cache_manifest(cache_manifest_path)
    cache_root = manifest_path.parent
    checkpoint_path = Path(checkpoint_path).expanduser().resolve()
    if sha256_file(checkpoint_path) != expected_checkpoint_sha256:
        raise ValueError("SAE checkpoint SHA256 mismatch")
    output = Path(output_dir).expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"feature-index output is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)

    torch_device = torch.device(device)
    bundle = load_checkpoint(checkpoint_path, map_location="cpu")
    if bundle.metadata.get("unit_id") != unit_id:
        raise ValueError("SAE checkpoint unit ID mismatch")
    # ``train(False)`` puts the module in inference mode (identical to the ``eval`` method).
    bundle.sae.to(torch_device).train(False)
    move_normalizer(bundle, torch_device)
    feature_count = bundle.sae.config.n_features
    if max_features is not None:
        if max_features <= 0:
            raise ValueError("max_features must be positive")
        feature_count = min(feature_count, max_features)
    image_count = int(cache["image_count"])
    token_count, hidden = (int(value) for value in cache["activation_shape_per_image"])
    if hidden != bundle.sae.config.input_dim:
        raise ValueError("cache hidden width does not match SAE input width")
    if sae_batch_tokens <= 0:
        raise ValueError("sae_batch_tokens must be positive")

    maxima = torch.full((image_count, feature_count), -torch.inf, dtype=torch.float32)
    token_indices = torch.zeros((image_count, feature_count), dtype=torch.int32)
    for shard in cache["shards"]:
        shard_path = cache_root / str(shard["path"])
        if sha256_file(shard_path) != shard["sha256"]:
            raise ValueError(f"activation shard checksum mismatch: {shard_path}")
        raw_batch = load_file(str(shard_path), device="cpu")["activations"]
        start = int(shard["start"])
        for offset in range(raw_batch.shape[0]):
            raw = raw_batch[offset].to(torch_device)
            image_max = torch.full((feature_count,), -torch.inf, device=torch_device, dtype=torch.float32)
            image_tokens = torch.zeros((feature_count,), device=torch_device, dtype=torch.long)
            for token_start in range(0, token_count, sae_batch_tokens):
                token_end = min(token_count, token_start + sae_batch_tokens)
                model_input = model_space_input(bundle.normalizer, raw[token_start:token_end])
                with torch.autocast(
                    device_type=torch_device.type, dtype=torch.bfloat16, enabled=torch_device.type == "cuda"
                ):
                    acts = bundle.sae(model_input).acts[:, :feature_count]
                values, local_tokens = acts.float().max(dim=0)
                better = values > image_max
                image_max[better] = values[better]
                image_tokens[better] = local_tokens[better] + token_start
                del model_input, acts, values, local_tokens
            maxima[start + offset] = image_max.cpu()
            token_indices[start + offset] = image_tokens.to(dtype=torch.int32).cpu()
        del raw_batch

    eligible, evidence_scores, evidence_images, evidence_tokens = stable_top_evidence(
        maxima,
        token_indices,
        top_units=top_units,
    )
    del maxima, token_indices
    if eligible.numel() == 0:
        raise RuntimeError("no feature has enough unique-image evidence")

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
    output_ids: list[Tensor] = []
    output_embeddings: list[Tensor] = []
    try:
        for start in range(0, eligible.numel(), feature_batch_size):
            stop = min(eligible.numel(), start + feature_batch_size)
            crops: list[Image.Image] = []
            for row in range(start, stop):
                for column in range(top_units):
                    image_index = int(evidence_images[row, column])
                    token_index = int(evidence_tokens[row, column])
                    image_row = image_rows[image_index]
                    crop = crop_token_patch(
                        image_cache.get(image_index, str(image_row["image_path"])),
                        token_index,
                        grid_shape=cast(tuple[int, int], token_grid),
                        crop_scale=crop_scale,
                    ).convert("RGB")
                    crops.append(crop)
            try:
                embeddings = encoder.encode_images(crops).reshape(stop - start, top_units, -1)
            finally:
                for crop in crops:
                    crop.close()
            centroids = activation_weighted_centroids(embeddings, evidence_scores[start:stop])
            output_ids.append(eligible[start:stop].to(dtype=torch.int64))
            output_embeddings.append(centroids.to(dtype=torch.float16))
            del embeddings, centroids
    finally:
        image_cache.close()

    payload_path = output / "index.safetensors"
    save_file(
        {
            "feature_ids": torch.cat(output_ids).contiguous(),
            "visual_embeddings": torch.cat(output_embeddings).contiguous(),
        },
        str(payload_path),
    )
    index_manifest = {
        "record_schema": INDEX_SCHEMA,
        "unit_id": unit_id,
        "checkpoint_sha256": expected_checkpoint_sha256,
        "encoder": {
            "model": visual_config.model_name,
            "revision": visual_config.revision,
            "precision": visual_config.precision,
        },
        "payload": {
            "path": payload_path.name,
            "sha256": sha256_file(payload_path),
            "feature_ids_tensor": "feature_ids",
            "embedding_tensor": "visual_embeddings",
        },
        "evidence": {
            "activation_cache_manifest_sha256": sha256_file(manifest_path),
            "activation_cache_environment": cache["environment_id"],
            "prompt_ids_sha256": cache["prompt_ids_sha256"],
            "top_unique_images": top_units,
            "eligible_feature_count": int(eligible.numel()),
            "dictionary_feature_count": int(bundle_feature_count(checkpoint_path)),
            "crop_rule": crop_rule_metadata(token_grid=cast(tuple[int, int], token_grid), crop_scale=crop_scale),
            "centroid": "positive-activation-weighted mean of L2-normalized patch embeddings",
        },
    }
    manifest_out = output / "manifest.json"
    write_json(manifest_out, index_manifest)
    verified = FeatureIndex.load(
        manifest_out,
        expected_unit_id=unit_id,
        expected_checkpoint_sha256=expected_checkpoint_sha256,
        expected_manifest_sha256=sha256_file(manifest_out),
    )
    write_json(
        output / "COMPLETE.json",
        {
            "record_schema": "e303-feature-index-complete.v1",
            "manifest_sha256": verified.manifest_sha256,
            "feature_count": int(verified.feature_ids.numel()),
            "embedding_dim": int(verified.embeddings.shape[1]),
        },
    )
    return index_manifest


def bundle_feature_count(checkpoint_path: str | Path) -> int:
    """Read a checkpoint dictionary width without retaining the model."""
    return int(load_checkpoint(checkpoint_path, map_location="cpu").sae.config.n_features)
