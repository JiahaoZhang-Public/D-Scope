"""Activation-gated latent scaling on SAE codes (paper App. F, "Activation-gated intervention").

``apply_gated_feature_scaling`` is the array-level rule: a selected latent is
multiplied by its scaling factor only where it exceeds its gate threshold.
During generation the same rule runs inside the model through
``dscope.steering.latent.register_gated_latent_scaling_hook``, which also
restores the SAE reconstruction error.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = ["apply_gated_feature_scaling"]


def apply_gated_feature_scaling(
    latents: ArrayLike,
    feature_ids: Sequence[int],
    *,
    thresholds: ArrayLike,
    scaling_factors: ArrayLike,
) -> NDArray[np.float64]:
    """Scale selected latents only above their all-concept mean activation."""
    output = np.asarray(latents, dtype=np.float64).copy()
    ids = np.asarray(feature_ids, dtype=np.int64)
    threshold_array = np.asarray(thresholds, dtype=np.float64)
    scaling_array = np.asarray(scaling_factors, dtype=np.float64)
    if output.ndim == 0 or not np.isfinite(output).all():
        raise ValueError("latents must be a finite tensor with a feature axis")
    if ids.ndim != 1 or ids.size == 0:
        raise ValueError("feature_ids must be a non-empty vector")
    if threshold_array.shape != ids.shape or scaling_array.shape != ids.shape:
        raise ValueError("thresholds and scaling_factors must be parallel to feature_ids")
    if (ids < 0).any() or (ids >= output.shape[-1]).any():
        raise ValueError("feature ID is outside the latent tensor")
    selected = output[..., ids]
    output[..., ids] = np.where(selected > threshold_array, selected * scaling_array, selected)
    return np.asarray(output, dtype=np.float64)
