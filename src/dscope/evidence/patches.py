"""Token-centred image patches for feature evidence: crop geometry, crop encoding, embedding gathers.

``infer_square_grid`` and ``crop_token_patch`` are defined in
``dscope.evaluate.crops`` (the semantic-coherence evaluator, one layer below,
uses the same geometry) and re-exported here.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol

import torch
from torch import Tensor

from dscope.evaluate.crops import crop_token_patch, infer_square_grid
from dscope.evidence.tracking import FeatureTopUnits

__all__ = [
    "BatchImageEncoder",
    "crop_token_patch",
    "encode_local_top_crops",
    "gather_sample_embeddings",
    "infer_square_grid",
]


class BatchImageEncoder(Protocol):
    """Image encoder that takes an explicit batch size."""

    def encode_images(self, images: Sequence[Any], *, batch_size: int) -> Tensor:
        """Encode PIL-like images into `[items, dim]` embeddings."""
        ...


def gather_sample_embeddings(embeddings: Tensor, sample_indices: Tensor) -> Tensor:
    """Gather `[features, units, dim]` embeddings from sample indices."""
    if sample_indices.numel() == 0:
        return embeddings.new_empty((*sample_indices.shape, embeddings.shape[-1]))
    safe_indices = sample_indices.clamp_min(0).long()
    return embeddings[safe_indices]


def encode_local_top_crops(
    encoder: BatchImageEncoder,
    images: Sequence[Any],
    top_units: FeatureTopUnits,
    *,
    token_grid: tuple[int, int],
    batch_size: int,
    crop_scale: float = 4.0,
) -> Tensor:
    """Encode patch crops for selected top units.

    Returns ``[features, units, dim]`` embeddings; units with a non-positive
    activation keep zero embeddings.
    """
    flat_samples = top_units.sample_indices.flatten()
    flat_tokens = top_units.token_indices.flatten()
    flat_values = top_units.values.flatten()
    output: Tensor | None = None
    positive_positions = (flat_values > 0).nonzero(as_tuple=False).flatten()

    for start in range(0, int(positive_positions.numel()), batch_size):
        positions = positive_positions[start : start + batch_size]
        crops = [
            crop_token_patch(
                images[int(flat_samples[position])],
                int(flat_tokens[position]),
                grid_shape=token_grid,
                crop_scale=crop_scale,
            )
            for position in positions
        ]
        embeddings = encoder.encode_images(crops, batch_size=batch_size)
        if output is None:
            output = embeddings.new_zeros((flat_values.shape[0], embeddings.shape[1]))
        output[positions] = embeddings

    if output is None:
        return torch.empty(*top_units.values.shape, 0)
    return output.reshape(*top_units.values.shape, output.shape[-1])
