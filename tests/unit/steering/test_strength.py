"""Relative-L2 steering strength ``||delta h_i|| = rho * R(t)`` and its hooks."""

from __future__ import annotations

import math

import pytest
import torch
from torch import nn

from dscope.hooks import HookSpec
from dscope.sae.normalize import ActivationNormalizer, NormalizerConfig
from dscope.steering.strength import (
    build_batched_relative_l2_decoder_delta,
    build_batched_relative_l2_raw_direction_delta,
    register_relative_l2_raw_direction_hook,
    residual_token_l2_rms,
)


def test_residual_token_l2_rms_uses_token_vector_norms() -> None:
    value = torch.tensor([[[3.0, 4.0], [0.0, 0.0]]])

    assert residual_token_l2_rms(value) == pytest.approx(math.sqrt(12.5))


def test_relative_l2_raw_delta_matches_rho_times_reference_norm() -> None:
    value = torch.randn(2, 6, 4)
    masks = torch.zeros(2, 6, dtype=torch.bool)
    masks[0, :3] = True
    masks[1, 2:5] = True
    directions = torch.tensor([[1.0, 2.0, 0.0, 0.0], [0.0, 0.0, 3.0, 4.0]])

    delta, reports = build_batched_relative_l2_raw_direction_delta(
        value,
        direction=directions,
        token_masks=masks,
        rho=0.1,
        reference_l2=torch.tensor([10.0, 20.0]),
    )

    assert delta[0, masks[0]].norm(dim=-1) == pytest.approx(torch.ones(3))
    assert delta[1, masks[1]].norm(dim=-1) == pytest.approx(torch.full((3,), 2.0))
    assert torch.count_nonzero(delta[~masks]) == 0
    assert reports[0].target_delta_l2 == pytest.approx(1.0)
    assert reports[1].target_delta_l2 == pytest.approx(2.0)


@pytest.mark.parametrize(
    "config",
    [
        NormalizerConfig(type="none"),
        NormalizerConfig(type="mean_center", center="mean"),
        NormalizerConfig(type="mean_center", center="geometric_median"),
        NormalizerConfig(type="layernorm_sqrt_d"),
        NormalizerConfig(type="rms"),
    ],
)
def test_relative_l2_decoder_delta_matches_across_paper_normalizers(config: NormalizerConfig) -> None:
    value = torch.randn(2, 8, 16)
    normalizer = ActivationNormalizer(config)
    normalizer.fit(value.reshape(-1, value.shape[-1]))
    masks = torch.ones(2, 8, dtype=torch.bool)

    delta, reports = build_batched_relative_l2_decoder_delta(
        value,
        direction=torch.randn(2, 16),
        normalizer=normalizer,
        token_masks=masks,
        rho=0.1,
        reference_l2=50.0,
    )

    assert delta[masks].norm(dim=-1) == pytest.approx(torch.full((16,), 5.0), rel=2e-6)
    assert {report.normalization_type for report in reports} == {config.type}


def test_relative_l2_hook_uses_per_invocation_direction_and_scale() -> None:
    root = nn.Module()
    root.blocks = nn.ModuleList([nn.Identity()])
    spec = HookSpec(name="b", module_path="blocks.0", activation_type="visual_resid_post", io="output")
    value = torch.zeros(1, 4, 3)
    reports: list = []
    handle = register_relative_l2_raw_direction_hook(
        root,
        spec,
        direction=[torch.tensor([1.0, 0.0, 0.0]), torch.tensor([0.0, 1.0, 0.0])],
        token_masks=torch.ones(4, dtype=torch.bool),
        rho=0.1,
        reference_l2=[10.0, 20.0],
        reports=reports,
    )
    try:
        first = root.blocks[0](value)
        second = root.blocks[0](value)
    finally:
        handle.remove()

    assert first[0, 0] == pytest.approx(torch.tensor([1.0, 0.0, 0.0]))
    assert second[0, 0] == pytest.approx(torch.tensor([0.0, 2.0, 0.0]))
    assert len(reports) == 2
