"""Fixed-direction and token-delta steering hooks."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from dscope.hooks import HookSpec
from dscope.steering.hooks import (
    HookInvocationCounter,
    apply_decoder_direction_to_tensor,
    apply_token_delta_to_channel_first_tensor,
    apply_token_delta_to_tensor,
    capture_channel_first_input,
    channel_first_to_token_last,
    register_channel_first_input_token_delta_hook,
    register_hook_invocation_counter,
    register_token_delta_hook,
    register_transport_direction_hook,
    steer_hook_output_with_mask,
    token_last_to_channel_first,
)


def test_apply_decoder_direction_global() -> None:
    value = torch.zeros(1, 3, 4)
    direction = torch.ones(4)
    out = apply_decoder_direction_to_tensor(value, direction=direction, alpha=2.0)
    assert torch.allclose(out, torch.full((1, 3, 4), 2.0))


def test_apply_decoder_direction_broadcasts_last_dimension() -> None:
    x = torch.zeros(2, 3, 4)
    direction = torch.arange(4, dtype=torch.float32)

    steered = apply_decoder_direction_to_tensor(x, direction=direction, alpha=2.0)

    assert steered.shape == x.shape
    assert torch.equal(steered[0, 0], direction * 2.0)


def test_apply_decoder_direction_masked_tokens_only() -> None:
    value = torch.zeros(1, 4, 2)  # 4 visual tokens
    direction = torch.ones(2)
    token_mask = torch.tensor([True, False, True, False])
    out = apply_decoder_direction_to_tensor(value, direction=direction, alpha=1.0, token_mask=token_mask)
    assert out[0, 0].tolist() == [1.0, 1.0]
    assert out[0, 1].tolist() == [0.0, 0.0]
    assert out[0, 2].tolist() == [1.0, 1.0]


def test_steer_hook_output_with_mask_handles_tuple_output() -> None:
    value = torch.zeros(1, 2, 2)
    direction = torch.ones(2)
    out = steer_hook_output_with_mask((value, "aux"), index=0, direction=direction, alpha=1.0)
    assert isinstance(out, tuple)
    assert torch.allclose(out[0], torch.ones(1, 2, 2))
    assert out[1] == "aux"


def test_steer_hook_output_replaces_indexed_tuple_tensor() -> None:
    output = (torch.zeros(1, 2), torch.ones(1, 2))
    direction = torch.tensor([3.0, 4.0])

    steered = steer_hook_output_with_mask(output, index=1, direction=direction, alpha=-0.5)

    assert isinstance(steered, tuple)
    assert torch.equal(steered[0], output[0])
    assert torch.equal(steered[1], torch.tensor([[-0.5, -1.0]]))


def test_register_transport_direction_hook_edits_module_output() -> None:
    model = nn.Sequential(nn.Identity())
    spec = HookSpec(name="identity", module_path="0", activation_type="visual_resid_post", io="output")
    direction = torch.tensor([1.0, -1.0])

    handle = register_transport_direction_hook(model, spec, direction=direction, alpha=3.0)
    try:
        output = model(torch.zeros(2, 4, 2))
    finally:
        handle.remove()

    assert torch.equal(output[0, 0], torch.tensor([3.0, -3.0]))


def test_apply_token_delta_supports_single_batch_broadcast() -> None:
    value = torch.zeros(2, 3, 4)
    delta = torch.arange(12, dtype=torch.float32).reshape(1, 3, 4)

    output = apply_token_delta_to_tensor(value, token_delta=delta)

    assert torch.equal(output[0], delta[0])
    assert torch.equal(output[1], delta[0])


def test_register_token_delta_hook_edits_module_output() -> None:
    root = nn.Module()
    root.blocks = nn.ModuleList([nn.Identity()])
    spec = HookSpec(name="b", module_path="blocks.0", activation_type="visual_resid_post", io="output")
    delta = torch.ones(1, 2, 3)
    handle = register_token_delta_hook(root, spec, token_delta=delta)
    try:
        output = root.blocks[0](torch.zeros(1, 2, 3))
    finally:
        handle.remove()

    assert torch.equal(output, delta)


def test_hook_invocation_counter_matches_repeated_diffusion_steps() -> None:
    root = nn.Module()
    root.blocks = nn.ModuleList([nn.Identity()])
    spec = HookSpec(name="b", module_path="blocks.0", activation_type="visual_resid_post", io="output")
    counter = HookInvocationCounter(expected=4)
    handle = register_hook_invocation_counter(root, spec, counter=counter)
    try:
        for _ in range(4):
            root.blocks[0](torch.zeros(1, 2, 3))
    finally:
        handle.remove()

    counter.validate()
    assert counter.observed == 4


def test_hook_invocation_counter_rejects_partial_step_application() -> None:
    counter = HookInvocationCounter(expected=8, observed=7)

    with pytest.raises(RuntimeError, match="observed 7, expected 8"):
        counter.validate()


def test_channel_first_round_trip_preserves_spatial_order() -> None:
    value = torch.arange(24, dtype=torch.float32).reshape(1, 3, 2, 4)

    token_last = channel_first_to_token_last(value)
    restored = token_last_to_channel_first(token_last, reference=value)

    assert token_last.shape == (1, 8, 3)
    assert torch.equal(restored, value)


def test_apply_channel_first_token_delta_broadcasts_batch() -> None:
    value = torch.zeros(2, 3, 2, 2)
    delta = torch.arange(12, dtype=torch.float32).reshape(1, 4, 3)

    output = apply_token_delta_to_channel_first_tensor(value, token_delta=delta)

    expected = token_last_to_channel_first(delta, reference=value)
    assert torch.equal(output, expected)


def test_channel_first_input_capture_and_intervention_hooks() -> None:
    root = nn.Module()
    root.layers = nn.ModuleList([nn.Identity()])
    spec = HookSpec(
        name="ffn_0",
        module_path="layers.0",
        activation_type="visual_ffn_post_activation",
        io="input",
    )
    captured: dict[str, torch.Tensor] = {}
    capture_handle = capture_channel_first_input(root, spec, destination=captured)
    delta = torch.ones(1, 4, 3)
    intervention_handle = register_channel_first_input_token_delta_hook(root, spec, token_delta=delta)
    try:
        output = root.layers[0](torch.zeros(1, 3, 2, 2))
    finally:
        intervention_handle.remove()
        capture_handle.remove()

    assert torch.equal(captured["ffn_0"], torch.zeros(1, 4, 3))
    assert torch.equal(output, torch.ones(1, 3, 2, 2))
