"""Steering hooks: add decoder directions or precomputed token deltas to module activations.

The low-level primitives behind the steering commands: add a fixed direction
``alpha * d`` to a module output, globally or restricted to a set of visual
tokens; add a precomputed token-wise delta to a token-last output or to a
channel-first input; count module invocations so a steering run can check
that the hook fired once per denoising step. The relative-L2 hooks in
:mod:`dscope.steering.strength` build their deltas per invocation instead.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from torch import Tensor, nn
from torch.utils.hooks import RemovableHandle

from dscope.hooks import HookSpec
from dscope.hooks.resolver import resolve_module_path

__all__ = [
    "HookInvocationCounter",
    "apply_decoder_direction_to_tensor",
    "apply_token_delta_to_channel_first_tensor",
    "apply_token_delta_to_tensor",
    "capture_channel_first_input",
    "channel_first_to_token_last",
    "edit_hook_output_with_token_delta",
    "register_channel_first_input_token_delta_hook",
    "register_hook_invocation_counter",
    "register_token_delta_hook",
    "register_transport_direction_hook",
    "steer_hook_output_with_mask",
    "token_last_to_channel_first",
]


@dataclass
class HookInvocationCounter:
    """Count one registered module's forward calls and enforce an expected total."""

    expected: int | None = None
    observed: int = 0

    def record(self) -> None:
        """Record one module invocation."""
        self.observed += 1

    def validate(self) -> None:
        """Raise when the observed count differs from the configured expectation."""
        if self.expected is None:
            return
        if self.expected <= 0:
            raise ValueError("expected hook invocations must be positive")
        if self.observed != self.expected:
            raise RuntimeError(f"hook invocation mismatch: observed {self.observed}, expected {self.expected}")


def register_hook_invocation_counter(
    root: nn.Module,
    spec: HookSpec,
    *,
    counter: HookInvocationCounter,
) -> RemovableHandle:
    """Register an audit-only pre-hook that counts every invocation of ``spec``."""
    module = resolve_module_path(root, spec.module_path)

    def hook(_module: nn.Module, _inputs: tuple[Any, ...]) -> None:
        counter.record()

    return module.register_forward_pre_hook(hook)


def apply_token_delta_to_tensor(value: Tensor, *, token_delta: Tensor) -> Tensor:
    """Add a precomputed token-wise intervention to a visual activation tensor."""
    if value.ndim < 3:
        raise ValueError("token-wise transport expects at least [batch, tokens, hidden]")
    if token_delta.ndim != value.ndim:
        raise ValueError(f"token delta rank must match activation rank: {token_delta.ndim} != {value.ndim}")
    if token_delta.shape[1:] != value.shape[1:]:
        raise ValueError(
            "token delta non-batch shape must match activation shape: "
            f"{tuple(token_delta.shape[1:])} != {tuple(value.shape[1:])}"
        )
    if token_delta.shape[0] not in {1, value.shape[0]}:
        raise ValueError(
            "token delta batch dimension must be one or match the activation batch: "
            f"{token_delta.shape[0]} not in {{1, {value.shape[0]}}}"
        )
    return value + token_delta.to(device=value.device, dtype=value.dtype)


def channel_first_to_token_last(value: Tensor) -> Tensor:
    """Flatten ``[batch, channels, *spatial]`` activations to token-last form."""
    if value.ndim < 3:
        raise ValueError("channel-first activations must be [batch, channels, *spatial]")
    return value.flatten(start_dim=2).transpose(1, 2)


def token_last_to_channel_first(token_delta: Tensor, *, reference: Tensor) -> Tensor:
    """Restore a token-last delta to the channel-first shape of ``reference``."""
    if reference.ndim < 3:
        raise ValueError("channel-first reference must be [batch, channels, *spatial]")
    if token_delta.ndim != 3:
        raise ValueError("channel-first token delta must be [batch, tokens, channels]")
    token_count = math.prod(reference.shape[2:])
    if token_delta.shape[1:] != (token_count, reference.shape[1]):
        raise ValueError(
            "token delta shape must match flattened channel-first activation: "
            f"{tuple(token_delta.shape[1:])} != {(token_count, reference.shape[1])}"
        )
    if token_delta.shape[0] not in {1, reference.shape[0]}:
        raise ValueError(
            "token delta batch dimension must be one or match the activation batch: "
            f"{token_delta.shape[0]} not in {{1, {reference.shape[0]}}}"
        )
    batch = reference.shape[0] if token_delta.shape[0] == 1 else token_delta.shape[0]
    expanded = token_delta.expand(batch, -1, -1)
    return expanded.transpose(1, 2).reshape(batch, reference.shape[1], *reference.shape[2:])


def apply_token_delta_to_channel_first_tensor(value: Tensor, *, token_delta: Tensor) -> Tensor:
    """Add a ``[batch, tokens, channels]`` delta to a channel-first activation."""
    restored = token_last_to_channel_first(token_delta, reference=value)
    return value + restored.to(device=value.device, dtype=value.dtype)


def edit_hook_output_with_token_delta(
    output: Any,
    *,
    index: int | None,
    token_delta: Tensor,
) -> Any:
    """Return a hook output with a precomputed token-wise delta added."""
    if isinstance(output, Tensor):
        if index is not None:
            raise ValueError("hook index cannot be used when module output is a tensor")
        return apply_token_delta_to_tensor(output, token_delta=token_delta)
    if isinstance(output, tuple | list):
        selected_index = index
        if selected_index is None:
            selected_index = next(
                (item_index for item_index, item in enumerate(output) if isinstance(item, Tensor)),
                None,
            )
        if selected_index is None:
            raise TypeError("module output sequence contains no tensor to edit")
        items = list(output)
        items[selected_index] = apply_token_delta_to_tensor(items[selected_index], token_delta=token_delta)
        return tuple(items) if isinstance(output, tuple) else items
    raise TypeError(f"unsupported hook output type for token-wise transport: {type(output).__name__}")


def apply_decoder_direction_to_tensor(
    value: Tensor,
    *,
    direction: Tensor,
    alpha: float,
    token_mask: Tensor | None = None,
) -> Tensor:
    """Apply one decoder direction globally or on selected visual tokens."""
    if value.shape[-1] != direction.shape[0]:
        raise ValueError(
            "decoder direction dimension does not match activation hidden size: "
            f"{direction.shape[0]} != {value.shape[-1]}"
        )
    direction_view = (1,) * (value.ndim - 1) + (direction.shape[0],)
    delta = direction.to(device=value.device, dtype=value.dtype).reshape(direction_view)
    if token_mask is None:
        return value + float(alpha) * delta
    if value.ndim < 3:
        raise ValueError("masked decoder-direction steering expects at least [batch, tokens, hidden]")
    token_shape = tuple(value.shape[1:-1])
    token_count = math.prod(token_shape)
    if token_mask.ndim != 1 or token_mask.shape[0] != token_count:
        raise ValueError(f"token mask must be [{token_count}], got {tuple(token_mask.shape)}")
    mask_view = (1, *token_shape, 1)
    mask = token_mask.to(device=value.device, dtype=value.dtype).reshape(mask_view)
    return value + float(alpha) * delta * mask


def steer_hook_output_with_mask(
    output: Any,
    *,
    index: int | None,
    direction: Tensor,
    alpha: float,
    token_mask: Tensor | None = None,
) -> Any:
    """Return a hook output steered globally or on selected visual tokens."""
    if isinstance(output, Tensor):
        if index is not None:
            raise ValueError("hook index cannot be used when module output is a tensor")
        return apply_decoder_direction_to_tensor(output, direction=direction, alpha=alpha, token_mask=token_mask)
    if isinstance(output, tuple | list):
        selected_index = index
        if selected_index is None:
            selected_index = next(
                (item_index for item_index, item in enumerate(output) if isinstance(item, Tensor)),
                None,
            )
        if selected_index is None:
            raise TypeError("module output sequence contains no tensor to steer")
        items = list(output)
        items[selected_index] = apply_decoder_direction_to_tensor(
            items[selected_index],
            direction=direction,
            alpha=alpha,
            token_mask=token_mask,
        )
        return tuple(items) if isinstance(output, tuple) else items
    raise TypeError(f"unsupported hook output type for steering: {type(output).__name__}")


def register_transport_direction_hook(
    root: nn.Module,
    spec: HookSpec,
    *,
    direction: Tensor,
    alpha: float,
    token_mask: Tensor | None = None,
) -> RemovableHandle:
    """Register a decoder-direction transport hook with optional token mask."""
    if spec.io != "output":
        raise ValueError("decoder-direction steering currently supports output hooks only")
    module = resolve_module_path(root, spec.module_path)

    def hook(_module: nn.Module, _inputs: tuple[Any, ...], output: Any) -> Any:
        return steer_hook_output_with_mask(
            output,
            index=spec.index,
            direction=direction,
            alpha=alpha,
            token_mask=token_mask,
        )

    return module.register_forward_hook(hook)


def register_token_delta_hook(
    root: nn.Module,
    spec: HookSpec,
    *,
    token_delta: Tensor,
) -> RemovableHandle:
    """Register a hook that adds a precomputed token-wise activation delta."""
    if spec.io != "output":
        raise ValueError("token-wise transport currently supports output hooks only")
    module = resolve_module_path(root, spec.module_path)

    def hook(_module: nn.Module, _inputs: tuple[Any, ...], output: Any) -> Any:
        return edit_hook_output_with_token_delta(output, index=spec.index, token_delta=token_delta)

    return module.register_forward_hook(hook)


def register_channel_first_input_token_delta_hook(
    root: nn.Module,
    spec: HookSpec,
    *,
    token_delta: Tensor,
) -> RemovableHandle:
    """Add a token-last delta to a module's channel-first tensor input."""
    if spec.io != "input":
        raise ValueError("channel-first input transport requires an input hook spec")
    if spec.index not in {None, 0}:
        raise ValueError("channel-first input transport only supports the first tensor input")
    module = resolve_module_path(root, spec.module_path)

    def hook(_module: nn.Module, inputs: tuple[Any, ...]) -> tuple[Any, ...]:
        if not inputs or not isinstance(inputs[0], Tensor):
            raise TypeError("channel-first transport module has no leading tensor input")
        items = list(inputs)
        items[0] = apply_token_delta_to_channel_first_tensor(inputs[0], token_delta=token_delta)
        return tuple(items)

    return module.register_forward_pre_hook(hook)


def capture_channel_first_input(
    root: nn.Module,
    spec: HookSpec,
    *,
    destination: dict[str, Tensor],
) -> RemovableHandle:
    """Capture a module's leading channel-first input as a CPU token-last tensor."""
    if spec.io != "input":
        raise ValueError("channel-first input capture requires an input hook spec")
    if spec.index not in {None, 0}:
        raise ValueError("channel-first input capture only supports the first tensor input")
    module = resolve_module_path(root, spec.module_path)

    def hook(_module: nn.Module, inputs: tuple[Any, ...]) -> None:
        if not inputs or not isinstance(inputs[0], Tensor):
            raise TypeError("channel-first capture module has no leading tensor input")
        destination[spec.name] = channel_first_to_token_last(inputs[0].detach()).cpu()

    return module.register_forward_pre_hook(hook)
