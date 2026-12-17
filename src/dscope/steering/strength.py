"""Relative-L2 steering strength ``||delta h_i||_2 = rho * R(t)`` (paper Sec. 3.3).

Every selected visual token receives a delta along the steering direction whose
L2 norm is ``rho`` times the reference residual scale ``R(t)`` of the current
denoising step (see :mod:`dscope.steering.calibration` for how ``R(t)`` is
measured). This is the only steering-strength definition in ``dscope``.

The builders work on one ``[batch, tokens, hidden]`` activation; the hooks
apply them on every invocation of a module output, taking the direction and
``R(t)`` for the ``i``-th invocation from per-step sequences when given.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass

import torch
from torch import Tensor, nn
from torch.utils.hooks import RemovableHandle

from dscope.hooks import HookSpec
from dscope.hooks.resolver import resolve_module_path
from dscope.sae.normalize import ActivationNormalizer
from dscope.steering.direction import decoder_direction_in_raw_space

__all__ = [
    "RelativeL2ScaleReport",
    "build_batched_relative_l2_decoder_delta",
    "build_batched_relative_l2_raw_direction_delta",
    "register_relative_l2_decoder_direction_hook",
    "register_relative_l2_raw_direction_hook",
    "residual_token_l2_rms",
]


@dataclass(frozen=True)
class RelativeL2ScaleReport:
    """Per-row measurements for ``||delta h||_2 = rho * R_l,t``."""

    normalization_type: str
    hidden_size: int
    selected_token_vectors: int
    rho: float
    reference_l2: float
    target_delta_l2: float
    final_delta_l2_min: float
    final_delta_l2_mean: float
    final_delta_l2_max: float

    def to_dict(self) -> dict[str, float | int | str]:
        """Serialize the scale report."""
        return asdict(self)


def residual_token_l2_rms(value: Tensor, *, eps: float = 1e-12) -> Tensor:
    """Return ``sqrt(mean_{batch,tokens} ||h||_2^2)`` for raw residuals."""
    if value.ndim != 3:
        raise ValueError("residual activations must be [batch, tokens, hidden]")
    scale = value.float().square().sum(dim=-1).mean().sqrt()
    if not bool(torch.isfinite(scale)) or float(scale) <= eps:
        raise ValueError("raw residual L2 RMS must be finite and positive")
    return scale


def _direction_rows(value: Tensor, direction: Tensor) -> Tensor:
    batch, _, hidden = value.shape
    if direction.ndim == 1 and direction.shape[0] == hidden:
        return direction.reshape(1, hidden).expand(batch, -1)
    if direction.ndim == 2 and direction.shape == (batch, hidden):
        return direction
    raise ValueError(f"direction must be [{hidden}] or [{batch}, {hidden}], got {tuple(direction.shape)}")


def _direction_grid(value: Tensor, direction: Tensor) -> Tensor:
    batch, tokens, hidden = value.shape
    if direction.ndim in {1, 2}:
        return _direction_rows(value, direction).reshape(batch, 1, hidden).expand(batch, tokens, hidden)
    if direction.shape == value.shape:
        return direction
    raise ValueError(
        f"direction must be [{hidden}], [{batch}, {hidden}], or {tuple(value.shape)}, got {tuple(direction.shape)}"
    )


def _row_values(value: float | Tensor, batch: int, *, name: str) -> Tensor:
    if isinstance(value, Tensor):
        if value.ndim == 0:
            return value.float().reshape(1).expand(batch)
        if value.shape == (batch,):
            return value.float()
        raise ValueError(f"{name} tensor must be scalar or [{batch}]")
    return torch.full((batch,), float(value), dtype=torch.float32)


def build_batched_relative_l2_raw_direction_delta(
    value: Tensor,
    *,
    direction: Tensor,
    token_masks: Tensor,
    rho: float | Tensor,
    reference_l2: float | Tensor,
    scale_label: str = "raw",
) -> tuple[Tensor, tuple[RelativeL2ScaleReport, ...]]:
    """Scale raw directions so every selected token has L2 norm ``rho * R``."""
    if value.ndim != 3:
        raise ValueError("batched activations must be [batch, tokens, hidden]")
    if token_masks.ndim == 1:
        token_masks = token_masks.reshape(1, -1).expand(value.shape[0], -1)
    if token_masks.shape != value.shape[:2]:
        raise ValueError(f"token masks must be {tuple(value.shape[:2])}, got {tuple(token_masks.shape)}")
    directions = _direction_grid(value, direction).to(device=value.device, dtype=torch.float32)
    direction_norms = directions.norm(dim=-1, keepdim=True)
    rho_values = _row_values(rho, value.shape[0], name="rho")
    reference_values = _row_values(reference_l2, value.shape[0], name="reference_l2")
    deltas = torch.zeros_like(value)
    reports: list[RelativeL2ScaleReport] = []
    for row in range(value.shape[0]):
        row_rho = float(rho_values[row])
        row_reference = float(reference_values[row])
        if not math.isfinite(row_rho) or row_rho < 0:
            raise ValueError("rho must be finite and non-negative")
        if not math.isfinite(row_reference) or row_reference <= 0:
            raise ValueError("reference_l2 must be finite and positive")
        mask = token_masks[row].to(device=value.device, dtype=torch.bool)
        selected = int(mask.sum())
        target = row_rho * row_reference
        if selected and target > 0:
            norms = direction_norms[row, mask]
            if bool((~torch.isfinite(norms)).any()) or bool((norms <= 1e-12).any()):
                raise ValueError("selected raw direction L2 norms must be finite and positive")
            row_delta = directions[row, mask] / norms * target
            deltas[row, mask] = row_delta.to(dtype=value.dtype)
            final_norms = deltas[row, mask].float().norm(dim=-1)
            minimum = float(final_norms.min())
            mean = float(final_norms.mean())
            maximum = float(final_norms.max())
        else:
            minimum = mean = maximum = 0.0
        reports.append(
            RelativeL2ScaleReport(
                normalization_type=scale_label,
                hidden_size=value.shape[-1],
                selected_token_vectors=selected,
                rho=row_rho,
                reference_l2=row_reference,
                target_delta_l2=target,
                final_delta_l2_min=minimum,
                final_delta_l2_mean=mean,
                final_delta_l2_max=maximum,
            )
        )
    return deltas, tuple(reports)


def build_batched_relative_l2_decoder_delta(
    value: Tensor,
    *,
    direction: Tensor,
    normalizer: ActivationNormalizer,
    token_masks: Tensor,
    rho: float | Tensor,
    reference_l2: float | Tensor,
) -> tuple[Tensor, tuple[RelativeL2ScaleReport, ...]]:
    """Map SAE directions to raw space, then apply matched relative-L2 scaling."""
    raw = decoder_direction_in_raw_space(value, direction, normalizer)
    return build_batched_relative_l2_raw_direction_delta(
        value,
        direction=raw,
        token_masks=token_masks,
        rho=rho,
        reference_l2=reference_l2,
        scale_label=normalizer.config.type,
    )


def _invocation_value(value: Tensor | Sequence[Tensor], invocation: int, *, name: str) -> Tensor:
    if isinstance(value, Tensor):
        return value
    if invocation >= len(value):
        raise RuntimeError(f"{name} has no value for hook invocation {invocation}")
    return value[invocation]


def _invocation_scale(value: float | Sequence[float], invocation: int) -> float:
    if isinstance(value, int | float):
        return float(value)
    if invocation >= len(value):
        raise RuntimeError(f"reference_l2 has no value for hook invocation {invocation}")
    return float(value[invocation])


def _edit_output(output: object, spec: HookSpec, edit: Callable[[Tensor], Tensor]) -> object:
    if isinstance(output, Tensor):
        if spec.index is not None:
            raise ValueError("hook index cannot be used when module output is a tensor")
        return edit(output)
    if isinstance(output, tuple | list):
        selected = spec.index
        if selected is None:
            selected = next((index for index, item in enumerate(output) if isinstance(item, Tensor)), None)
        if selected is None:
            raise TypeError("module output sequence contains no tensor to steer")
        items = list(output)
        items[selected] = edit(items[selected])
        return tuple(items) if isinstance(output, tuple) else items
    raise TypeError(f"unsupported hook output type: {type(output).__name__}")


def register_relative_l2_raw_direction_hook(
    root: nn.Module,
    spec: HookSpec,
    *,
    direction: Tensor | Sequence[Tensor],
    token_masks: Tensor,
    rho: float | Tensor,
    reference_l2: float | Sequence[float],
    scale_label: str = "raw",
    reports: list[tuple[RelativeL2ScaleReport, ...]] | None = None,
) -> RemovableHandle:
    """Apply raw matched-L2 directions with an optional per-step schedule."""
    if spec.io != "output":
        raise ValueError("relative-L2 raw steering requires an output hook")
    module = resolve_module_path(root, spec.module_path)
    invocation = 0

    def edit(tensor: Tensor) -> Tensor:
        nonlocal invocation
        delta, invocation_reports = build_batched_relative_l2_raw_direction_delta(
            tensor,
            direction=_invocation_value(direction, invocation, name="direction"),
            token_masks=token_masks,
            rho=rho,
            reference_l2=_invocation_scale(reference_l2, invocation),
            scale_label=scale_label,
        )
        invocation += 1
        if reports is not None:
            reports.append(invocation_reports)
        return tensor + delta

    def hook(_module: nn.Module, _inputs: tuple[object, ...], output: object) -> object:
        return _edit_output(output, spec, edit)

    return module.register_forward_hook(hook)


def register_relative_l2_decoder_direction_hook(
    root: nn.Module,
    spec: HookSpec,
    *,
    direction: Tensor | Sequence[Tensor],
    normalizer: ActivationNormalizer,
    token_masks: Tensor,
    rho: float | Tensor,
    reference_l2: float | Sequence[float],
    reports: list[tuple[RelativeL2ScaleReport, ...]] | None = None,
) -> RemovableHandle:
    """Apply SAE decoder directions with matched relative-L2 scaling."""
    if spec.io != "output":
        raise ValueError("relative-L2 decoder steering requires an output hook")
    module = resolve_module_path(root, spec.module_path)
    invocation = 0

    def edit(tensor: Tensor) -> Tensor:
        nonlocal invocation
        delta, invocation_reports = build_batched_relative_l2_decoder_delta(
            tensor,
            direction=_invocation_value(direction, invocation, name="direction"),
            normalizer=normalizer,
            token_masks=token_masks,
            rho=rho,
            reference_l2=_invocation_scale(reference_l2, invocation),
        )
        invocation += 1
        if reports is not None:
            reports.append(invocation_reports)
        return tensor + delta

    def hook(_module: nn.Module, _inputs: tuple[object, ...], output: object) -> object:
        return _edit_output(output, spec, edit)

    return module.register_forward_hook(hook)
