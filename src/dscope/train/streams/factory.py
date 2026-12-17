"""Config-driven activation streams for single-SAE training.

Builds the double-buffer stream selected by an experiment config: the
deterministic synthetic stream for CPU smoke runs, or prompt-driven model
activations through ``dscope.train.producer``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal, cast

import torch

from dscope.models.base import ModelAdapter
from dscope.train.producer import PromptActivationProducer
from dscope.train.streams.base import ActivationStream
from dscope.train.streams.double_buffer import BufferStorageDtype, DoubleBufferActivationStream


def build_synthetic_stream(config: dict[str, Any], *, seed_offset: int = 0) -> DoubleBufferActivationStream:
    """Build a deterministic synthetic stream for smoke tests."""
    runtime = config.get("runtime", {})
    activation = config.get("activation", {})
    stream_config = config.get("stream", {})
    input_dim = int(activation.get("hidden_dim", runtime.get("synthetic_hidden_dim", 16)))
    producer_batch = int(runtime.get("synthetic_forward_batch", 4))
    tokens = int(runtime.get("synthetic_tokens", 8))
    seed = int(config.get("train", {}).get("seed", 0)) + seed_offset
    generator = torch.Generator()
    generator.manual_seed(seed)

    def producer() -> torch.Tensor:
        return torch.randn(producer_batch, tokens, input_dim, generator=generator)

    return DoubleBufferActivationStream(
        producer,
        buffer_tokens=int(stream_config.get("buffer_tokens", 65_536)),
        seed=int(stream_config.get("seed", seed)),
        shuffle=bool(stream_config.get("shuffle", True)),
        storage_dtype=cast(BufferStorageDtype, str(stream_config.get("storage_dtype", "preserve"))),
        max_buffer_bytes=(
            None if stream_config.get("max_buffer_bytes") is None else int(stream_config["max_buffer_bytes"])
        ),
    )


class PreloadedActivationStream:
    """Return a preloaded first batch before delegating to another stream."""

    def __init__(self, first_batch: dict[str, Any], stream: ActivationStream) -> None:
        self.first_batch = first_batch
        self.stream = stream

    def next_batch(self, batch_size_tokens: int) -> dict[str, Any]:
        """Return the first batch once, then delegate."""
        if self.first_batch:
            batch = self.first_batch
            self.first_batch = {}
            if batch["x"].shape[0] != batch_size_tokens:
                raise ValueError("preloaded batch size does not match requested batch size")
            return batch
        return self.stream.next_batch(batch_size_tokens)


def build_stream_factory(
    config: dict[str, Any],
    *,
    split: Literal["train", "validation", "evaluation"] = "train",
    max_records: int | None = None,
    shuffle: bool | None = None,
    buffer_tokens: int | None = None,
    prompt_batch_size: int | None = None,
    adapter: ModelAdapter | None = None,
) -> Callable[[int], DoubleBufferActivationStream]:
    """Return a factory that creates independent streams."""
    runtime = config.get("runtime", {})
    model = config.get("model", {})
    if runtime.get("synthetic", False) or model.get("type") == "synthetic":

        def synthetic_factory(seed_offset: int = 0) -> DoubleBufferActivationStream:
            return build_synthetic_stream(config, seed_offset=seed_offset)

        return synthetic_factory

    def factory(seed_offset: int = 0) -> DoubleBufferActivationStream:
        stream_config = config.get("stream", {})
        producer = PromptActivationProducer(
            config,
            seed_offset=seed_offset,
            split=split,
            max_records=max_records,
            shuffle=(bool(stream_config.get("shuffle", True)) if shuffle is None else shuffle),
            prompt_batch_size=prompt_batch_size,
            adapter=adapter,
        )
        return DoubleBufferActivationStream(
            producer,
            buffer_tokens=int(
                buffer_tokens if buffer_tokens is not None else stream_config.get("buffer_tokens", 65_536)
            ),
            seed=int(stream_config.get("seed", 0)) + seed_offset,
            shuffle=(bool(stream_config.get("shuffle", True)) if shuffle is None else shuffle),
            storage_dtype=cast(BufferStorageDtype, str(stream_config.get("storage_dtype", "preserve"))),
            max_buffer_bytes=(
                None if stream_config.get("max_buffer_bytes") is None else int(stream_config["max_buffer_bytes"])
            ),
        )

    return factory
