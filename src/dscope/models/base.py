"""Model adapter contracts.

The SAE trainer consumes activation streams and must not depend on concrete
SANA, PixArt, or future DiT module names. Adapters isolate model-specific
loading, prompt encoding, inference, and activation hook integration.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import torch
from torch import nn

from dscope.hooks import HookSpec


@dataclass(frozen=True)
class AdapterBatch:
    """A model-adapter output batch with optional metadata."""

    value: Any
    metadata: dict[str, Any] = field(default_factory=dict)


class ModelAdapter(Protocol):
    """Common interface for visual DiT and text-encoder adapters."""

    name: str

    def load(self, config: Mapping[str, Any]) -> None:
        """Load model components from a config mapping."""

    def encode_prompts(self, prompts: Sequence[str]) -> AdapterBatch:
        """Return model-specific text conditioning for prompt strings."""

    def sample_latents(self, batch_size: int, seed: int | None = None) -> AdapterBatch:
        """Return initial visual latent noise."""

    def get_timesteps(self, num_inference_steps: int) -> AdapterBatch:
        """Return scheduler timesteps for the requested inference length."""

    def forward_visual(
        self,
        latents: Any,
        timestep: Any,
        text_condition: Any,
        hooks: Any | None = None,
    ) -> AdapterBatch:
        """Run a visual transformer forward pass with optional hooks."""

    def forward_text(self, prompts: Sequence[str], hooks: Any | None = None) -> AdapterBatch:
        """Run a text encoder forward pass with optional hooks."""

    def decode_latents(self, latents: Any) -> AdapterBatch:
        """Decode visual latents into images when evaluation needs them."""


class VisualModelAdapter(ModelAdapter, Protocol):
    """Additional contract required by visual DiT training and steering."""

    device: torch.device
    config: dict[str, Any]

    def visual_transformer(self) -> nn.Module:
        """Return the transformer module that owns visual hook paths."""

    def resolve_visual_hook(self, layer: int, hook_mode: str) -> HookSpec:
        """Resolve a concise layer/mode request to a model-specific hook."""

    def capture_visual_activations(
        self,
        prompts: Sequence[str],
        hook_specs: Any,
        inference: Mapping[str, Any],
        **kwargs: Any,
    ) -> AdapterBatch:
        """Generate visual latents and return hook-name activation tensors."""

    def generate_images(
        self,
        prompts: Sequence[str],
        inference: Mapping[str, Any],
        **kwargs: Any,
    ) -> AdapterBatch:
        """Generate images without requiring activation capture."""

    def generate_images_and_capture_visual_activations(
        self,
        prompts: Sequence[str],
        hook_specs: Any,
        inference: Mapping[str, Any],
        **kwargs: Any,
    ) -> AdapterBatch:
        """Generate images and return visual activations from the same forward."""


class AdapterNotLoadedError(RuntimeError):
    """Raised when adapter methods are called before loading model state."""
