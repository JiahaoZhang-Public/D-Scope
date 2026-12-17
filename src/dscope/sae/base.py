"""Shared sparse-autoencoder contracts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from torch import Tensor

SAEType = Literal["topk", "vanilla_l1", "jumprelu"]


@dataclass(frozen=True)
class SAEOutput:
    """Common forward-pass output for supported SAE families."""

    x_hat: Tensor
    preacts: Tensor
    acts: Tensor
    active_feature_indices: Tensor
    auxk_loss: Tensor
    sparsity_loss: Tensor


def mean_l0(acts: Tensor) -> Tensor:
    """Return the mean number of positive features per token."""
    if acts.ndim != 2:
        raise ValueError("SAE activations must be shaped [tokens, features]")
    return (acts > 0).sum(dim=-1).float().mean()
