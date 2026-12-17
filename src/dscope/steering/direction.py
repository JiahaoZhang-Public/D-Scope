"""SAE decoder directions mapped into the raw residual space of the hooked activation (paper Sec. 3.3).

An SAE trained on normalized activations has decoder directions in model
(normalized) space. Steering adds a delta to the raw residual stream, so each
direction is first mapped back through the activation normalizer:

- ``none`` / ``mean_center``: the direction is already a raw direction;
- ``mean_scalar_norm`` / ``mean_std`` / ``rms``: multiply by the fitted scale;
- ``layernorm_sqrt_d``: project onto the zero-mean tangent space and scale by
  each token's local standard deviation divided by ``sqrt(d)``.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

from dscope.sae.normalize import ActivationNormalizer

__all__ = ["decoder_direction_in_raw_space"]


def decoder_direction_in_raw_space(
    value: Tensor,
    direction: Tensor,
    normalizer: ActivationNormalizer,
) -> Tensor:
    """Map shared or per-row SAE directions into raw token-wise deltas."""
    if value.ndim != 3:
        raise ValueError("activations must be [batch, tokens, hidden]")
    batch, tokens, hidden = value.shape
    if direction.ndim == 1 and direction.shape[0] == hidden:
        direction_rows = direction.reshape(1, hidden).expand(batch, -1)
    elif direction.ndim == 2 and direction.shape == (batch, hidden):
        direction_rows = direction
    else:
        raise ValueError(f"decoder direction must be [{hidden}] or [{batch}, {hidden}], got {tuple(direction.shape)}")
    if not normalizer.fitted:
        raise RuntimeError("SAE normalizer must be fitted before steering")

    direction_rows = direction_rows.to(device=value.device, dtype=torch.float32)
    normalization_type = normalizer.config.type
    if normalization_type in {"none", "mean_center"}:
        raw = direction_rows.reshape(batch, 1, hidden).expand(batch, tokens, hidden)
    elif normalization_type in {"mean_scalar_norm", "mean_std", "rms"}:
        if normalizer.scale is None:
            raise RuntimeError(f"{normalization_type} normalizer has no fitted scale")
        scale = normalizer.scale.to(device=value.device, dtype=torch.float32)
        raw_direction = direction_rows * scale
        raw = raw_direction.reshape(batch, 1, hidden).expand(batch, tokens, hidden)
    elif normalization_type == "layernorm_sqrt_d":
        tangent_direction = direction_rows - direction_rows.mean(dim=-1, keepdim=True)
        tangent_norms = tangent_direction.square().mean(dim=-1)
        if bool((tangent_norms <= normalizer.config.eps).any()):
            raise ValueError("LayerNorm decoder direction has no mean-zero component")
        centered = value.float() - value.float().mean(dim=-1, keepdim=True)
        local_std = centered.square().mean(dim=-1, keepdim=True).add(normalizer.config.eps).sqrt()
        raw = local_std * tangent_direction.reshape(batch, 1, hidden) / math.sqrt(hidden)
    else:
        raise ValueError(f"unsupported steering normalizer: {normalization_type}")
    if not bool(torch.isfinite(raw).all()):
        raise ValueError("raw decoder-direction delta contains non-finite values")
    return raw
