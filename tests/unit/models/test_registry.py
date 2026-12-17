from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from dscope.models.base import AdapterBatch
from dscope.models.registry import AdapterRegistry


class FakeAdapter:
    name = "fake"

    def load(self, config: Mapping[str, Any]) -> None:
        self.config = dict(config)

    def encode_prompts(self, prompts: Sequence[str]) -> AdapterBatch:
        return AdapterBatch(value=list(prompts))

    def sample_latents(self, batch_size: int, seed: int | None = None) -> AdapterBatch:
        return AdapterBatch(value=(batch_size, seed))

    def get_timesteps(self, num_inference_steps: int) -> AdapterBatch:
        return AdapterBatch(value=list(range(num_inference_steps)))

    def forward_visual(
        self, latents: Any, timestep: Any, text_condition: Any, hooks: Any | None = None
    ) -> AdapterBatch:
        return AdapterBatch(value=latents)

    def forward_text(self, prompts: Sequence[str], hooks: Any | None = None) -> AdapterBatch:
        return AdapterBatch(value=list(prompts))

    def decode_latents(self, latents: Any) -> AdapterBatch:
        return AdapterBatch(value=latents)


def test_adapter_registry_normalizes_names() -> None:
    registry = AdapterRegistry()
    registry.register("fake-adapter", FakeAdapter)

    adapter = registry.create("fake_adapter")

    assert adapter.name == "fake"
    assert registry.names() == ["fake_adapter"]
