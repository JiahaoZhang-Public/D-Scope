"""Decoder directions mapped into raw residual space."""

from __future__ import annotations

import math

import pytest
import torch

from dscope.sae.normalize import ActivationNormalizer, NormalizerConfig
from dscope.steering.direction import decoder_direction_in_raw_space


def _normalizer(kind: str, x: torch.Tensor) -> ActivationNormalizer:
    normalizer = ActivationNormalizer(NormalizerConfig(type=kind))  # type: ignore[arg-type]
    normalizer.fit(x.reshape(-1, x.shape[-1]))
    return normalizer


def test_rms_normalizer_maps_decoder_direction_through_fitted_scale() -> None:
    value = torch.arange(24, dtype=torch.float32).reshape(1, 6, 4)
    normalizer = _normalizer("rms", value)
    direction = torch.tensor([1.0, 2.0, 3.0, 4.0])

    raw = decoder_direction_in_raw_space(value, direction, normalizer)

    assert normalizer.scale is not None
    assert torch.allclose(raw[0, 0], direction * normalizer.scale)


def test_layernorm_direction_uses_each_tokens_local_scale_and_zero_mean_tangent() -> None:
    base = torch.tensor([[-1.0, 0.0, 1.0, 2.0], [-10.0, 0.0, 10.0, 20.0]])
    value = base.reshape(1, 2, 4)
    direction = torch.tensor([1.0, 2.0, 3.0, 8.0])
    normalizer = _normalizer("layernorm_sqrt_d", value)

    raw = decoder_direction_in_raw_space(value, direction, normalizer)

    assert raw[0, 1].norm() > raw[0, 0].norm()
    assert raw.mean(dim=-1) == pytest.approx(torch.zeros(1, 2), abs=1e-6)
    ratio = float(raw[0, 1].norm() / raw[0, 0].norm())
    assert ratio == pytest.approx(10.0, rel=1e-5)


def test_direction_shape_must_match_teacher_activation_width() -> None:
    value = torch.randn(1, 4, 8)
    normalizer = _normalizer("none", value)

    with pytest.raises(ValueError, match=r"must be \[8\]"):
        decoder_direction_in_raw_space(value, torch.ones(7), normalizer)


def test_layernorm_mapping_preserves_hidden_width_scaling() -> None:
    value = torch.randn(2, 3, 16)
    normalizer = _normalizer("layernorm_sqrt_d", value)
    direction = torch.arange(16, dtype=torch.float32)

    raw = decoder_direction_in_raw_space(value, direction, normalizer)

    assert raw.shape == value.shape
    assert math.isfinite(float(raw.norm()))


def test_layernorm_batched_directions_keep_independent_zero_mean_tangents() -> None:
    value = torch.randn(2, 8, 4)
    directions = torch.tensor([[1.0, 2.0, 3.0, 8.0], [8.0, 3.0, 2.0, 1.0]])

    raw = decoder_direction_in_raw_space(
        value,
        directions,
        _normalizer("layernorm_sqrt_d", value),
    )

    assert raw.shape == value.shape
    assert raw.mean(dim=-1) == pytest.approx(torch.zeros(2, 8), abs=1e-6)
    assert not torch.allclose(raw[0], raw[1])
