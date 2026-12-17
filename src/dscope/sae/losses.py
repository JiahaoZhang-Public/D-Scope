"""SAE metric and loss helpers."""

from __future__ import annotations

import torch
import torch.nn.functional as functional
from torch import Tensor


def mse_loss(x_hat: Tensor, x: Tensor) -> Tensor:
    """Mean squared reconstruction error."""
    return functional.mse_loss(x_hat, x)


def explained_variance(x_hat: Tensor, x: Tensor) -> Tensor:
    """Explained variance over all examples and dimensions."""
    residual_var = torch.var(x - x_hat, unbiased=False)
    target_var = torch.var(x, unbiased=False).clamp_min(1e-12)
    return 1.0 - residual_var / target_var  # type: ignore[no-any-return, unused-ignore]
