"""Latent-space edits: feature ablation and gated latent scaling, applied through the SAE.

Both edits run the SAE on the hooked residual, change selected latents, decode,
and add only the reconstruction delta ``decode(edited) - decode(original)``
back to the residual, so the SAE's reconstruction error is preserved. The
delta is mapped from SAE (normalized) space back to the hooked activation
space first. Gated scaling multiplies a latent only where it exceeds a gate
threshold (the style-suppression application uses all-concept means as gates).
``pixel_mask_to_token_mask`` restricts either edit to a region.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, cast

import torch
from torch import Tensor, nn
from torch.utils.hooks import RemovableHandle

from dscope.hooks import HookSpec
from dscope.hooks.resolver import resolve_module_path
from dscope.sae.base import SAEOutput
from dscope.sae.factory import SAEModel
from dscope.sae.normalize import ActivationNormalizer, uses_raw_activation_space
from dscope.steering.masks import mask_image_to_token_mask

__all__ = [
    "apply_gated_latent_scaling_to_tensor",
    "apply_latent_ablation_to_tensor",
    "pixel_mask_to_token_mask",
    "register_gated_latent_scaling_hook",
    "register_latent_ablation_hook",
]


def pixel_mask_to_token_mask(
    mask_image: Any,
    *,
    token_count: int,
    token_grid: str | int = "auto",
    threshold: float = 0.5,
) -> Tensor:
    """Downsample a binary mask image to a flattened ``[token_count]`` token mask."""
    return mask_image_to_token_mask(
        mask_image,
        token_count=token_count,
        token_grid=token_grid,
        threshold=threshold,
    )


def _model_delta_to_raw_space(
    value: Tensor,
    delta_model: Tensor,
    normalizer: ActivationNormalizer,
) -> Tensor:
    """Map an SAE-space reconstruction delta back to the hooked activation space."""
    if value.shape != delta_model.shape:
        raise ValueError("value and model-space delta must have the same shape")
    normalization_type = normalizer.config.type
    if uses_raw_activation_space(normalization_type):
        return delta_model
    if normalization_type in {"mean_scalar_norm", "mean_std", "rms"}:
        if normalizer.scale is None:
            raise RuntimeError(f"{normalization_type} normalizer has no fitted scale")
        return delta_model * normalizer.scale.to(device=value.device, dtype=delta_model.dtype)
    if normalization_type != "layernorm_sqrt_d":
        raise ValueError(f"unsupported SAE normalizer: {normalization_type}")

    hidden = value.shape[-1]
    flat = value.reshape(-1, hidden).float()
    delta = delta_model.reshape(-1, hidden).float()
    mean = flat.mean(dim=-1, keepdim=True)
    centered = flat - mean
    std = centered.square().mean(dim=-1, keepdim=True).add(normalizer.config.eps).sqrt()
    normalized = normalizer.transform(flat)
    edited = normalized + delta
    edited = edited - edited.mean(dim=-1, keepdim=True)
    edited_rms = edited.square().mean(dim=-1, keepdim=True).add(normalizer.config.eps).sqrt()
    edited = edited / edited_rms * math.sqrt(hidden)
    raw_edited = mean + edited * std / math.sqrt(hidden)
    return (raw_edited - flat).reshape_as(value).to(delta_model.dtype)


@torch.no_grad()
def apply_latent_ablation_to_tensor(
    value: Tensor,
    *,
    sae: SAEModel,
    normalizer: ActivationNormalizer,
    feature_id: int,
    strength: float = 1.0,
    token_mask: Tensor | None = None,
) -> Tensor:
    """Subtract one SAE feature's reconstructed contribution, optionally on a mask.

    ``strength`` scales how much of the feature's contribution is removed
    (``1.0`` removes it once). When ``token_mask`` is given, only the selected
    visual tokens are edited.
    """
    hidden = value.shape[-1]
    raw_space = uses_raw_activation_space(normalizer.config.type)
    flat = value.reshape(-1, hidden).float()
    x_model = flat if raw_space else normalizer.transform(flat)
    output = cast(SAEOutput, sae(x_model))
    edited = output.acts.clone()
    edited[:, feature_id] = 0.0
    decoded = cast(Tensor, sae.decoder(edited))
    delta_model = (float(strength) * (decoded - output.x_hat)).reshape(value.shape)
    delta = _model_delta_to_raw_space(value, delta_model, normalizer).to(value.dtype)
    if token_mask is None:
        return value + delta
    if value.ndim < 3:
        raise ValueError("masked latent ablation expects at least [batch, tokens, hidden]")
    token_shape = tuple(value.shape[1:-1])
    token_count = math.prod(token_shape)
    if token_mask.ndim != 1 or token_mask.shape[0] != token_count:
        raise ValueError(f"token mask must be [{token_count}], got {tuple(token_mask.shape)}")
    mask = token_mask.to(device=value.device, dtype=value.dtype).reshape((1, *token_shape, 1))
    return value + delta * mask


@torch.no_grad()
def apply_gated_latent_scaling_to_tensor(
    value: Tensor,
    *,
    sae: SAEModel,
    normalizer: ActivationNormalizer,
    feature_ids: Sequence[int],
    thresholds: Tensor,
    scaling_factors: Tensor,
    token_mask: Tensor | None = None,
) -> Tensor:
    """Scale selected SAE latents only where they exceed supplied gate means.

    The returned edit is ``value + (reconstruction_edited - reconstruction)``.
    Adding only the reconstruction delta preserves the SAE's original
    reconstruction residual. ``thresholds`` and ``scaling_factors`` are parallel
    to ``feature_ids``; SAeUron supplies all-concept means as thresholds and
    target-mean times multiplier as scaling factors.
    """
    ids = [int(feature_id) for feature_id in feature_ids]
    if not ids:
        raise ValueError("feature_ids must not be empty")
    if len(ids) != len(set(ids)):
        raise ValueError("feature_ids must be unique")
    if min(ids) < 0 or max(ids) >= sae.config.n_features:
        raise ValueError(f"feature IDs must be in [0, {sae.config.n_features})")
    if thresholds.ndim != 1 or scaling_factors.ndim != 1:
        raise ValueError("thresholds and scaling_factors must be vectors")
    if thresholds.shape[0] != len(ids) or scaling_factors.shape[0] != len(ids):
        raise ValueError("thresholds and scaling_factors must be parallel to feature_ids")
    if not bool(torch.isfinite(thresholds).all()) or not bool(torch.isfinite(scaling_factors).all()):
        raise ValueError("thresholds and scaling_factors must be finite")

    hidden = value.shape[-1]
    raw_space = uses_raw_activation_space(normalizer.config.type)
    flat = value.reshape(-1, hidden).float()
    x_model = flat if raw_space else normalizer.transform(flat)
    output = cast(SAEOutput, sae(x_model))
    edited = output.acts.clone()
    selected = edited[:, ids]
    threshold_values = thresholds.to(device=selected.device, dtype=selected.dtype)
    scaling_values = scaling_factors.to(device=selected.device, dtype=selected.dtype)
    edited[:, ids] = torch.where(
        selected > threshold_values,
        selected * scaling_values,
        selected,
    )
    decoded = cast(Tensor, sae.decoder(edited))
    delta_model = (decoded - output.x_hat).reshape(value.shape)
    delta = _model_delta_to_raw_space(value, delta_model, normalizer).to(value.dtype)
    if token_mask is None:
        return value + delta
    if value.ndim < 3:
        raise ValueError("masked latent scaling expects at least [batch, tokens, hidden]")
    token_shape = tuple(value.shape[1:-1])
    token_count = math.prod(token_shape)
    if token_mask.ndim != 1 or token_mask.shape[0] != token_count:
        raise ValueError(f"token mask must be [{token_count}], got {tuple(token_mask.shape)}")
    mask = token_mask.to(device=value.device, dtype=value.dtype).reshape((1, *token_shape, 1))
    return value + delta * mask


def register_latent_ablation_hook(
    root: nn.Module,
    spec: HookSpec,
    *,
    sae: SAEModel,
    normalizer: ActivationNormalizer,
    feature_id: int,
    strength: float = 1.0,
    token_mask: Tensor | None = None,
) -> RemovableHandle:
    """Register a forward hook that latent-ablates one feature on a module output."""
    if spec.io != "output":
        raise ValueError("latent ablation currently supports output hooks only")
    module = resolve_module_path(root, spec.module_path)

    def edit(tensor: Tensor) -> Tensor:
        return apply_latent_ablation_to_tensor(
            tensor,
            sae=sae,
            normalizer=normalizer,
            feature_id=feature_id,
            strength=strength,
            token_mask=token_mask,
        )

    def hook(_module: nn.Module, _inputs: tuple[Any, ...], output: Any) -> Any:
        if isinstance(output, Tensor):
            if spec.index is not None:
                raise ValueError("hook index cannot be used when module output is a tensor")
            return edit(output)
        if isinstance(output, tuple | list):
            selected = spec.index
            if selected is None:
                selected = next(
                    (i for i, item in enumerate(output) if isinstance(item, Tensor)),
                    None,
                )
            if selected is None:
                raise TypeError("module output sequence contains no tensor to ablate")
            items = list(output)
            items[selected] = edit(items[selected])
            return tuple(items) if isinstance(output, tuple) else items
        raise TypeError(f"unsupported hook output type for ablation: {type(output).__name__}")

    return module.register_forward_hook(hook)


def register_gated_latent_scaling_hook(
    root: nn.Module,
    spec: HookSpec,
    *,
    sae: SAEModel,
    normalizer: ActivationNormalizer,
    feature_ids: Sequence[int],
    thresholds: Tensor,
    scaling_factors: Tensor,
    token_mask: Tensor | None = None,
) -> RemovableHandle:
    """Register a reconstruction-error-preserving gated latent scaling hook."""
    if spec.io != "output":
        raise ValueError("gated latent scaling currently supports output hooks only")
    module = resolve_module_path(root, spec.module_path)

    def edit(tensor: Tensor) -> Tensor:
        return apply_gated_latent_scaling_to_tensor(
            tensor,
            sae=sae,
            normalizer=normalizer,
            feature_ids=feature_ids,
            thresholds=thresholds,
            scaling_factors=scaling_factors,
            token_mask=token_mask,
        )

    def hook(_module: nn.Module, _inputs: tuple[Any, ...], output: Any) -> Any:
        if isinstance(output, Tensor):
            if spec.index is not None:
                raise ValueError("hook index cannot be used when module output is a tensor")
            return edit(output)
        if isinstance(output, tuple | list):
            selected = spec.index
            if selected is None:
                selected = next(
                    (i for i, item in enumerate(output) if isinstance(item, Tensor)),
                    None,
                )
            if selected is None:
                raise TypeError("module output sequence contains no tensor to scale")
            items = list(output)
            items[selected] = edit(items[selected])
            return tuple(items) if isinstance(output, tuple) else items
        raise TypeError(f"unsupported hook output type for latent scaling: {type(output).__name__}")

    return module.register_forward_hook(hook)
