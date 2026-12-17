"""Frozen-SAE token encoding and top-K image pooling."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

import torch
from torch import Tensor

from dscope.applications.readout.data import ReadoutImage
from dscope.sae.checkpoint import CheckpointBundle
from dscope.sae.normalize import uses_raw_activation_space


def encode_tokens(bundle: CheckpointBundle, hidden: Tensor) -> Tensor:
    """SAE feature activations ``[tokens, features]`` for raw hidden states ``[tokens, dim]``.

    The input is mapped to the space the SAE was trained on: raw activations for
    ``none``/``mean_center`` (the SAE subtracts its learned bias internally),
    otherwise the checkpoint's fitted normalizer.
    """
    if hidden.ndim != 2:
        raise ValueError("hidden states must be [tokens, dim]")
    raw = hidden.float()
    model_input = raw if uses_raw_activation_space(bundle.normalizer.config.type) else bundle.normalizer.transform(raw)
    with torch.inference_mode():
        activations: Tensor = bundle.sae(model_input).acts
    return activations.float()


def topk_means(activations: Tensor, ks: Sequence[int]) -> Tensor:
    """Mean of each feature's ``k`` largest token activations, as ``[len(ks), features]``."""
    if activations.ndim != 2:
        raise ValueError("activations must be [tokens, features]")
    k_values = torch.tensor([int(k) for k in ks], dtype=torch.long)
    if k_values.numel() == 0 or int(k_values.min()) < 1 or int(k_values.max()) > activations.shape[0]:
        raise ValueError(f"every K must lie in [1, {activations.shape[0]}]")
    ordered = activations.T.contiguous().sort(dim=1, descending=True).values
    return (ordered.cumsum(dim=1)[:, k_values - 1] / k_values).T.contiguous()


def pool_saved_activations(
    images: Sequence[ReadoutImage],
    index_root: str | Path,
    bundle: CheckpointBundle,
    ks: Sequence[int],
    *,
    tensor_key: str = "H",
    progress: Callable[[int, int], None] | None = None,
) -> Tensor:
    """Pooled scores ``[images, len(ks), features]`` from each image's saved hidden states."""
    from safetensors.torch import load_file

    root = Path(index_root)
    pooled: list[Tensor] = []
    for position, image in enumerate(images):
        if not image.activation_path:
            raise ValueError(f"{image.image_id} has no activation_path")
        path = Path(image.activation_path)
        hidden = load_file(str(path if path.is_absolute() else root / path))[tensor_key]
        pooled.append(topk_means(encode_tokens(bundle, hidden), ks))
        if progress is not None:
            progress(position + 1, len(images))
    return torch.stack(pooled)
