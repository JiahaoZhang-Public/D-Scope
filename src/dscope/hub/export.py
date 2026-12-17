"""Reusable helpers for producing inference-only SAE checkpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

SAFE_METADATA_KEYS = (
    "activation_source",
    "auxk_coef",
    "auxk_enabled",
    "hook_name",
    "input_center",
    "input_statistics",
    "input_transform",
    "layer_id",
    "learning_rate",
    "model_name",
    "num_inference_steps",
    "one_step_timestep",
    "outlier_severity_gamma",
    "sae_batch_size",
    "sae_type",
    "scheduler_config",
    "sparsity_coefficient",
    "sparsity_warmup_steps",
    "top_k",
)


def _convert_tensor_dtype(value: Any, *, dtype: torch.dtype | None) -> Any:
    if dtype is None:
        return value
    if torch.is_tensor(value) and value.is_floating_point():
        return value.to(dtype=dtype)
    if isinstance(value, dict):
        return {key: _convert_tensor_dtype(item, dtype=dtype) for key, item in value.items()}
    if isinstance(value, list):
        return [_convert_tensor_dtype(item, dtype=dtype) for item in value]
    if isinstance(value, tuple):
        return tuple(_convert_tensor_dtype(item, dtype=dtype) for item in value)
    return value


def sanitize_checkpoint(checkpoint: dict[str, Any]) -> dict[str, Any]:
    """Return a loadable SAE-only checkpoint without training-private state."""
    metadata = checkpoint.get("metadata", {})
    if not isinstance(metadata, dict):
        metadata = {}
    return {
        "format_version": checkpoint.get("format_version", 1),
        "sae_config": dict(checkpoint["sae_config"]),
        "sae_state_dict": checkpoint["sae_state_dict"],
        "normalizer": checkpoint["normalizer"],
        "metadata": {key: metadata[key] for key in SAFE_METADATA_KEYS if key in metadata and metadata[key] is not None},
        "trainer_state": {},
        "optimizer_state": None,
    }


def export_checkpoint(
    source: str | Path,
    destination: str | Path,
    *,
    dtype: torch.dtype | None,
    include_training_state: bool,
) -> None:
    """Write a loadable checkpoint with training state removed by default."""
    checkpoint = torch.load(source, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict):
        raise ValueError(f"expected checkpoint dict: {source}")
    checkpoint = dict(checkpoint)
    if include_training_state:
        checkpoint["optimizer_state"] = None
    else:
        checkpoint = sanitize_checkpoint(checkpoint)
    if dtype is not None:
        checkpoint["sae_state_dict"] = _convert_tensor_dtype(checkpoint["sae_state_dict"], dtype=dtype)
        checkpoint["normalizer"] = _convert_tensor_dtype(checkpoint["normalizer"], dtype=dtype)
    output = Path(destination)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, output)
