from __future__ import annotations

import pytest
import torch
from torch import nn

from dscope.hooks import (
    ActivationCapture,
    HookSpec,
    normalize_activation,
    resolve_module_path,
)


class TinyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.transformer = nn.Module()
        self.transformer.blocks = nn.ModuleList([nn.Linear(4, 4), nn.Linear(4, 4)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.transformer.blocks:
            x = block(x)
        return x


class ResidualBlock(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + 2.0


def test_resolve_module_path_supports_numeric_indices() -> None:
    model = TinyModel()
    module = resolve_module_path(model, "transformer.blocks.1")
    assert module is model.transformer.blocks[1]


def test_activation_capture_normalizes_to_batch_tokens_hidden() -> None:
    model = TinyModel()
    spec = HookSpec(
        name="block_0",
        module_path="transformer.blocks.0",
        activation_type="visual_resid_post",
        io="output",
    )

    with ActivationCapture(model, [spec]) as capture:
        _ = model(torch.ones(2, 3, 4))

    captured = capture.tensors()["block_0"]
    assert captured.shape == (2, 3, 4)


def test_normalize_activation_flattens_spatial_dimensions() -> None:
    tensor = torch.zeros(2, 4, 4, 8)
    normalized = normalize_activation(tensor)
    assert normalized.shape == (2, 16, 8)


def test_activation_capture_computes_block_output_minus_input() -> None:
    block = ResidualBlock()
    model = nn.Module()
    model.block = block
    spec = HookSpec(
        name="block_00_update",
        module_path="block",
        activation_type="visual_block_update",
        io="output_minus_input",
    )

    with ActivationCapture(model, [spec]) as capture:
        _ = model.block(torch.ones(2, 3, 4))

    captured = capture.tensors()["block_00_update"]
    assert captured.shape == (2, 3, 4)
    assert captured.dtype == torch.float32
    assert torch.equal(captured, torch.full((2, 3, 4), 2.0))


def test_activation_capture_rejects_mismatched_block_update_shapes() -> None:
    class BadResidualBlock(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x[..., :2]

    model = nn.Module()
    model.block = BadResidualBlock()
    spec = HookSpec(
        name="bad_update",
        module_path="block",
        activation_type="visual_block_update",
        io="output_minus_input",
    )

    with (
        pytest.raises(ValueError, match="matching normalized input/output shapes"),
        ActivationCapture(model, [spec]),
    ):
        _ = model.block(torch.ones(1, 3, 4))
