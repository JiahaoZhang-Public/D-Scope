"""Activation patching helpers."""

from __future__ import annotations

from typing import Literal

from torch import Tensor

PatchMode = Literal["replace", "delta"]


def reconstruction_patch(x: Tensor, x_hat: Tensor, *, mode: PatchMode = "replace", beta: float = 1.0) -> Tensor:
    """Patch activations with SAE reconstructions."""
    if x.shape != x_hat.shape:
        raise ValueError("x and x_hat must have matching shapes")
    if mode == "replace":
        return x_hat
    if mode == "delta":
        return x + beta * (x_hat - x)
    raise ValueError(f"unsupported patch mode: {mode}")
