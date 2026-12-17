"""Activation capture context manager."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from torch import Tensor, nn
from torch.utils.hooks import RemovableHandle

from dscope.hooks.resolver import resolve_module_path
from dscope.hooks.specs import HookSpec


@dataclass(frozen=True)
class CapturedActivation:
    """Captured hook activation normalized to `[batch, tokens, hidden]`."""

    spec: HookSpec
    tensor: Tensor


def select_activation(value: Any, index: int | None) -> Any:
    """Select a tensor from tuple/list/model outputs when requested."""
    if index is not None:
        return value[index]
    if isinstance(value, Tensor):
        return value
    if isinstance(value, tuple | list):
        for item in value:
            if isinstance(item, Tensor):
                return item
    if hasattr(value, "last_hidden_state"):
        return value.last_hidden_state
    if hasattr(value, "hidden_states"):
        hidden_states = value.hidden_states
        if hidden_states:
            return hidden_states[-1]
    return value


def normalize_activation(value: Any, *, index: int | None = None) -> Tensor:
    """Normalize model-specific activation outputs to `[batch, tokens, hidden]`."""
    selected = select_activation(value, index)
    if not isinstance(selected, Tensor):
        raise TypeError(f"hook activation is not a tensor: {type(selected).__name__}")
    tensor = selected.detach()
    if tensor.ndim == 1:
        return tensor.reshape(1, 1, tensor.shape[0])
    if tensor.ndim == 2:
        return tensor.unsqueeze(1)
    if tensor.ndim == 3:
        return tensor
    if tensor.ndim > 3:
        return tensor.reshape(tensor.shape[0], -1, tensor.shape[-1])
    raise ValueError("activation tensor must have at least one dimension")


class ActivationCapture:
    """Register forward hooks and collect normalized activations."""

    def __init__(self, model: nn.Module, hook_specs: Iterable[HookSpec]) -> None:
        self.model = model
        self.hook_specs = list(hook_specs)
        self.activations: dict[str, CapturedActivation] = {}
        self._handles: list[RemovableHandle] = []

    def __enter__(self) -> ActivationCapture:
        for spec in self.hook_specs:
            module = resolve_module_path(self.model, spec.module_path)
            handle = module.register_forward_hook(self._make_hook(spec))
            self._handles.append(handle)
        return self

    def __exit__(self, exc_type: object, exc_value: object, traceback: object) -> None:
        self.close()

    def close(self) -> None:
        """Remove all registered hooks."""
        while self._handles:
            self._handles.pop().remove()

    def clear(self) -> None:
        """Clear captured activations without removing hooks."""
        self.activations.clear()

    def _make_hook(self, spec: HookSpec) -> Any:
        def hook(_module: nn.Module, inputs: tuple[Any, ...], output: Any) -> None:
            if spec.io == "output_minus_input":
                input_tensor = normalize_activation(
                    inputs,
                    index=0 if spec.input_index is None else spec.input_index,
                )
                output_tensor = normalize_activation(output, index=spec.output_index)
                if input_tensor.shape != output_tensor.shape:
                    raise ValueError(
                        "block-update hook requires matching normalized input/output shapes: "
                        f"{tuple(input_tensor.shape)} != {tuple(output_tensor.shape)}"
                    )
                tensor = output_tensor.float() - input_tensor.float()
            else:
                value = inputs if spec.io == "input" else output
                tensor = normalize_activation(value, index=spec.index)
            self.activations[spec.name] = CapturedActivation(spec=spec, tensor=tensor)

        return hook

    def tensors(self) -> dict[str, Tensor]:
        """Return captured tensors keyed by hook name."""
        return {name: captured.tensor for name, captured in self.activations.items()}
