"""Double-buffer shuffled activation stream."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any, Literal

import torch
from torch import Tensor

from dscope.train.streams.base import ActivationBatch

ProducerOutput = Tensor | ActivationBatch | dict[str, Any]
BufferStorageDtype = Literal["preserve", "bf16", "fp16", "fp32"]


def resolve_storage_dtype(name: BufferStorageDtype, source: torch.dtype) -> torch.dtype:
    """Resolve a configured activation-buffer dtype."""
    if name == "preserve":
        return source
    return {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp32": torch.float32,
    }[name]


def flatten_activation(tensor: Tensor) -> Tensor:
    """Flatten `[B, N, D]`-like activations into `[B*N, D]` token vectors."""
    if tensor.ndim == 1:
        return tensor.reshape(1, tensor.shape[0])
    if tensor.ndim == 2:
        return tensor
    if tensor.ndim >= 3:
        return tensor.reshape(-1, tensor.shape[-1])
    raise ValueError("activation tensor must have at least one dimension")


def coerce_activation_batch(output: ProducerOutput) -> ActivationBatch:
    """Coerce producer outputs into a flattened activation batch."""
    if isinstance(output, ActivationBatch):
        return ActivationBatch(x=flatten_activation(output.x), metadata=dict(output.metadata))
    if isinstance(output, Tensor):
        return ActivationBatch(x=flatten_activation(output), metadata={})
    if isinstance(output, dict):
        if "x" not in output:
            raise KeyError("producer output dict must contain key 'x'")
        metadata = output.get("metadata", {})
        if not isinstance(metadata, dict):
            raise TypeError("producer output metadata must be a dict")
        return ActivationBatch(x=flatten_activation(output["x"]), metadata=dict(metadata))
    raise TypeError(f"unsupported producer output type: {type(output).__name__}")


class DoubleBufferActivationStream:
    """Serve shuffled SAE token batches from producer-filled double buffers."""

    def __init__(
        self,
        producer: Callable[[], ProducerOutput],
        *,
        buffer_tokens: int,
        seed: int = 0,
        shuffle: bool = True,
        storage_dtype: BufferStorageDtype = "preserve",
        max_buffer_bytes: int | None = None,
    ) -> None:
        if buffer_tokens <= 0:
            raise ValueError("buffer_tokens must be positive")
        self.producer = producer
        self.buffer_tokens = buffer_tokens
        self.shuffle = shuffle
        if storage_dtype not in ("preserve", "bf16", "fp16", "fp32"):
            raise ValueError(f"unsupported activation-buffer dtype: {storage_dtype}")
        if max_buffer_bytes is not None and max_buffer_bytes <= 0:
            raise ValueError("max_buffer_bytes must be positive when provided")
        self.storage_dtype = storage_dtype
        self.max_buffer_bytes = max_buffer_bytes
        self.seed = seed
        self.generator = torch.Generator()
        self.generator.manual_seed(seed)
        self._device_generators: dict[str, torch.Generator] = {}
        self._active: Tensor | None = None
        self._inactive: Tensor | None = None
        self._cursor = 0
        self._refills = 0
        self._last_refill_seconds = 0.0
        self._last_chunk_metadata: list[dict[str, Any]] = []
        self._last_refill_chunk_metadata: list[dict[str, Any]] = []
        self._last_producer_calls = 0
        self._buffer_capacity_bytes = 0
        self._max_backlog_bytes_observed = 0
        self._producer_remainder: ActivationBatch | None = None

    def next_batch(self, batch_size_tokens: int) -> dict[str, Any]:
        """Return a shuffled token batch, refilling/swapping buffers as needed."""
        if batch_size_tokens <= 0:
            raise ValueError("batch_size_tokens must be positive")
        refills_before = self._refills
        parts: list[Tensor] = []
        while sum(part.shape[0] for part in parts) < batch_size_tokens:
            if self._active is None or self._cursor >= self._active.shape[0]:
                self._activate_next_buffer()
            assert self._active is not None
            needed = batch_size_tokens - sum(part.shape[0] for part in parts)
            available = self._active.shape[0] - self._cursor
            take = min(needed, available)
            parts.append(self._active[self._cursor : self._cursor + take])
            self._cursor += take
        x = torch.cat(parts, dim=0) if len(parts) > 1 else parts[0]
        refill_count_delta = self._refills - refills_before
        refill_happened = refill_count_delta > 0
        active_remaining = 0 if self._active is None else int(self._active.shape[0]) - self._cursor
        remainder_tokens = 0 if self._producer_remainder is None else int(self._producer_remainder.x.shape[0])
        active_bytes = (
            0 if self._active is None else active_remaining * self._active.shape[1] * self._active.element_size()
        )
        remainder_bytes = (
            0
            if self._producer_remainder is None
            else self._producer_remainder.x.numel() * self._producer_remainder.x.element_size()
        )
        backlog_bytes = active_bytes + remainder_bytes
        self._max_backlog_bytes_observed = max(self._max_backlog_bytes_observed, backlog_bytes)
        return ActivationBatch(
            x=x,
            metadata={
                "source": "double_buffer",
                "buffer_tokens": self.buffer_tokens,
                "refills": self._refills,
                "refill_happened": refill_happened,
                "refill_count_delta": refill_count_delta,
                "refill_seconds": self._last_refill_seconds if refill_happened else 0.0,
                "last_refill_seconds": self._last_refill_seconds,
                "chunk_metadata": self._last_chunk_metadata,
                "refill_chunk_metadata": self._last_refill_chunk_metadata if refill_happened else [],
                "producer_calls": self._last_producer_calls if refill_happened else 0,
                "buffer_capacity_bytes": self._buffer_capacity_bytes,
                "buffer_storage_dtype": str(x.dtype),
                "buffer_backlog_tokens": active_remaining + remainder_tokens,
                "buffer_backlog_bytes": backlog_bytes,
                "buffer_max_backlog_bytes": self._max_backlog_bytes_observed,
                "producer_remainder_tokens": remainder_tokens,
            },
        ).as_dict()

    def _activate_next_buffer(self) -> None:
        if self._inactive is None:
            self._fill_inactive()
        self._active, self._inactive = self._inactive, None
        assert self._active is not None
        if self.shuffle and self._active.shape[0] > 1:
            order = self._shuffle_order(self._active)
            self._active = self._active[order]
        self._cursor = 0

    def _shuffle_order(self, tensor: Tensor) -> Tensor:
        """Create permutation indices on the activation device."""
        if tensor.device.type == "cpu":
            return torch.randperm(tensor.shape[0], generator=self.generator)
        key = str(tensor.device)
        generator = self._device_generators.get(key)
        if generator is None:
            generator = torch.Generator(device=tensor.device)
            generator.manual_seed(self.seed)
            self._device_generators[key] = generator
        return torch.randperm(
            tensor.shape[0],
            generator=generator,
            device=tensor.device,
        )

    def _fill_inactive(self) -> None:
        start_time = time.perf_counter()
        chunks: list[Tensor] = []
        metadata: list[dict[str, Any]] = []
        hidden_dim: int | None = None
        token_count = 0
        producer_calls = 0
        while token_count < self.buffer_tokens:
            if self._producer_remainder is None:
                batch = coerce_activation_batch(self.producer())
                producer_calls += 1
                metadata.append(batch.metadata)
            else:
                batch = self._producer_remainder
                self._producer_remainder = None
            if batch.x.ndim != 2:
                raise ValueError("producer activations must flatten to [tokens, hidden]")
            if batch.x.shape[0] == 0:
                raise ValueError("producer returned an empty activation chunk")
            target_dtype = resolve_storage_dtype(self.storage_dtype, batch.x.dtype)
            x = batch.x.to(dtype=target_dtype)
            if hidden_dim is None:
                hidden_dim = x.shape[1]
                capacity_bytes = self.buffer_tokens * hidden_dim * x.element_size()
                if self.max_buffer_bytes is not None and capacity_bytes > self.max_buffer_bytes:
                    raise MemoryError(
                        f"activation buffer exceeds max_buffer_bytes: {capacity_bytes} > {self.max_buffer_bytes}"
                    )
                self._buffer_capacity_bytes = capacity_bytes
            elif x.shape[1] != hidden_dim:
                raise ValueError(
                    f"producer hidden dimension changed from {hidden_dim} to {x.shape[1]}",
                )
            needed = self.buffer_tokens - token_count
            take = min(needed, int(x.shape[0]))
            chunks.append(x[:take])
            token_count += take
            if take < x.shape[0]:
                self._producer_remainder = ActivationBatch(x=x[take:], metadata=dict(batch.metadata))
                retained_bytes = self._buffer_capacity_bytes + self._producer_remainder.x.numel() * x.element_size()
                if self.max_buffer_bytes is not None and retained_bytes > self.max_buffer_bytes:
                    raise MemoryError(
                        "activation buffer plus producer remainder exceeds max_buffer_bytes: "
                        f"{retained_bytes} > {self.max_buffer_bytes}"
                    )
        inactive = torch.cat(chunks, dim=0)
        self._inactive = inactive
        self._last_refill_chunk_metadata = metadata
        if metadata:
            self._last_chunk_metadata = metadata
        self._last_producer_calls = producer_calls
        self._last_refill_seconds = time.perf_counter() - start_time
        self._refills += 1
