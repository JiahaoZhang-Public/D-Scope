"""Bounded aligned activation buffering for multiple SAE units."""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import Tensor

from dscope.train.streams.double_buffer import BufferStorageDtype, flatten_activation, resolve_storage_dtype


@dataclass(frozen=True)
class MultiLayerProducerBatch:
    """One aligned multi-hook activation chunk from a shared model forward."""

    x: Mapping[str, Tensor]
    metadata: dict[str, Any] = field(default_factory=dict)


MultiLayerProducerOutput = MultiLayerProducerBatch | Mapping[str, Tensor] | dict[str, Any]


def coerce_multi_layer_batch(value: MultiLayerProducerOutput) -> MultiLayerProducerBatch:
    """Normalize supported producer outputs to one multi-layer batch."""
    if isinstance(value, MultiLayerProducerBatch):
        return value
    if isinstance(value, dict) and "x" in value:
        x = value["x"]
        metadata = value.get("metadata", {})
        if not isinstance(x, Mapping):
            raise TypeError("multi-layer producer 'x' must be a tensor mapping")
        if not isinstance(metadata, dict):
            raise TypeError("multi-layer producer metadata must be a mapping")
        return MultiLayerProducerBatch(x=x, metadata=metadata)
    if isinstance(value, Mapping):
        return MultiLayerProducerBatch(x=value)
    raise TypeError(f"unsupported multi-layer producer output: {type(value).__name__}")


class MultiLayerActivationStream:
    """Return aligned token batches from a bounded set of activation tensors."""

    def __init__(
        self,
        producer: Callable[[], MultiLayerProducerOutput],
        *,
        activation_names: Sequence[str],
        buffer_tokens: int,
        seed: int = 0,
        shuffle: bool = True,
        storage_dtype: BufferStorageDtype = "preserve",
        max_buffer_bytes: int | None = None,
    ) -> None:
        names = tuple(activation_names)
        if not names or len(names) != len(set(names)):
            raise ValueError("activation_names must be non-empty and unique")
        if buffer_tokens <= 0:
            raise ValueError("buffer_tokens must be positive")
        if storage_dtype not in ("preserve", "bf16", "fp16", "fp32"):
            raise ValueError(f"unsupported activation-buffer dtype: {storage_dtype}")
        if max_buffer_bytes is not None and max_buffer_bytes <= 0:
            raise ValueError("max_buffer_bytes must be positive when provided")
        self.producer = producer
        self.activation_names = names
        self.buffer_tokens = buffer_tokens
        self.shuffle = shuffle
        self.storage_dtype = storage_dtype
        self.max_buffer_bytes = max_buffer_bytes
        self.seed = seed
        self._cpu_generator = torch.Generator().manual_seed(seed)
        self._device_generators: dict[str, torch.Generator] = {}
        self._active: dict[str, Tensor] | None = None
        self._cursor = 0
        self._remainder: MultiLayerProducerBatch | None = None
        self._hidden_dims: dict[str, int] = {}
        self._refills = 0
        self._last_refill_seconds = 0.0
        self._last_refill_metadata: list[dict[str, Any]] = []
        self._last_producer_calls = 0
        self._buffer_capacity_bytes = 0
        self._max_backlog_bytes = 0

    def next_batch(self, batch_size_tokens: int) -> dict[str, Any]:
        """Return one aligned batch for every activation name."""
        if batch_size_tokens <= 0:
            raise ValueError("batch_size_tokens must be positive")
        refills_before = self._refills
        parts: dict[str, list[Tensor]] = {name: [] for name in self.activation_names}
        remaining = batch_size_tokens
        while remaining > 0:
            if self._active is None or self._cursor >= self._active_token_count():
                self._refill()
            assert self._active is not None
            available = self._active_token_count() - self._cursor
            take = min(remaining, available)
            for name in self.activation_names:
                parts[name].append(self._active[name][self._cursor : self._cursor + take])
            self._cursor += take
            remaining -= take
        x = {name: tensors[0] if len(tensors) == 1 else torch.cat(tensors, dim=0) for name, tensors in parts.items()}
        refill_happened = self._refills > refills_before
        backlog_tokens, backlog_bytes = self._backlog()
        self._max_backlog_bytes = max(self._max_backlog_bytes, backlog_bytes)
        return {
            "x": x,
            "metadata": {
                "activation_names": list(self.activation_names),
                "buffer_tokens": self.buffer_tokens,
                "refill_happened": refill_happened,
                "refill_count": self._refills,
                "refill_count_delta": self._refills - refills_before,
                "refill_seconds": self._last_refill_seconds if refill_happened else 0.0,
                "refill_metadata": self._last_refill_metadata if refill_happened else [],
                "producer_calls": self._last_producer_calls if refill_happened else 0,
                "buffer_capacity_bytes": self._buffer_capacity_bytes,
                "buffer_backlog_tokens": backlog_tokens,
                "buffer_backlog_bytes": backlog_bytes,
                "buffer_max_backlog_bytes": self._max_backlog_bytes,
                "buffer_storage_dtype": {name: str(tensor.dtype) for name, tensor in x.items()},
            },
        }

    def _active_token_count(self) -> int:
        if self._active is None:
            return 0
        return int(self._active[self.activation_names[0]].shape[0])

    def _refill(self) -> None:
        started = time.perf_counter()
        chunks: dict[str, list[Tensor]] = {name: [] for name in self.activation_names}
        metadata: list[dict[str, Any]] = []
        token_count = 0
        producer_calls = 0
        while token_count < self.buffer_tokens:
            if self._remainder is None:
                batch = self._normalize_batch(coerce_multi_layer_batch(self.producer()))
                producer_calls += 1
                metadata.append(batch.metadata)
            else:
                batch = self._remainder
                self._remainder = None
            available = int(batch.x[self.activation_names[0]].shape[0])
            needed = self.buffer_tokens - token_count
            take = min(needed, available)
            for name in self.activation_names:
                chunks[name].append(batch.x[name][:take])
            token_count += take
            if take < available:
                self._remainder = MultiLayerProducerBatch(
                    x={name: batch.x[name][take:] for name in self.activation_names},
                    metadata=dict(batch.metadata),
                )
                self._enforce_byte_budget()
        active = {
            name: tensors[0] if len(tensors) == 1 else torch.cat(tensors, dim=0) for name, tensors in chunks.items()
        }
        if self.shuffle and self.buffer_tokens > 1:
            order = self._shuffle_order(active[self.activation_names[0]])
            active = {name: tensor[order] for name, tensor in active.items()}
        self._active = active
        self._cursor = 0
        self._refills += 1
        self._last_refill_seconds = time.perf_counter() - started
        self._last_refill_metadata = metadata
        self._last_producer_calls = producer_calls
        self._enforce_byte_budget()

    def _normalize_batch(self, batch: MultiLayerProducerBatch) -> MultiLayerProducerBatch:
        if set(batch.x) != set(self.activation_names):
            raise ValueError(f"producer activation names changed: {sorted(batch.x)} != {sorted(self.activation_names)}")
        normalized: dict[str, Tensor] = {}
        token_counts: set[int] = set()
        devices: set[str] = set()
        for name in self.activation_names:
            tensor = flatten_activation(batch.x[name])
            target_dtype = resolve_storage_dtype(self.storage_dtype, tensor.dtype)
            tensor = tensor.to(dtype=target_dtype)
            hidden_dim = int(tensor.shape[1])
            previous_dim = self._hidden_dims.setdefault(name, hidden_dim)
            if previous_dim != hidden_dim:
                raise ValueError(f"activation {name} hidden dimension changed: {previous_dim} != {hidden_dim}")
            normalized[name] = tensor
            token_counts.add(int(tensor.shape[0]))
            devices.add(str(tensor.device))
        if len(token_counts) != 1:
            raise ValueError("producer activations must have the same aligned token count")
        if len(devices) != 1:
            raise ValueError("producer activations must be on the same device")
        self._buffer_capacity_bytes = sum(
            self.buffer_tokens * tensor.shape[1] * tensor.element_size() for tensor in normalized.values()
        )
        self._enforce_byte_budget(extra=normalized)
        return MultiLayerProducerBatch(x=normalized, metadata=dict(batch.metadata))

    def _shuffle_order(self, tensor: Tensor) -> Tensor:
        if tensor.device.type == "cpu":
            return torch.randperm(tensor.shape[0], generator=self._cpu_generator)
        key = str(tensor.device)
        generator = self._device_generators.get(key)
        if generator is None:
            generator = torch.Generator(device=tensor.device).manual_seed(self.seed)
            self._device_generators[key] = generator
        return torch.randperm(tensor.shape[0], generator=generator, device=tensor.device)

    def _backlog(self) -> tuple[int, int]:
        active_tokens = max(self._active_token_count() - self._cursor, 0)
        active_bytes = 0
        if self._active is not None:
            active_bytes = sum(
                active_tokens * tensor.shape[1] * tensor.element_size() for tensor in self._active.values()
            )
        remainder_tokens = 0
        remainder_bytes = 0
        if self._remainder is not None:
            remainder_tokens = int(self._remainder.x[self.activation_names[0]].shape[0])
            remainder_bytes = sum(tensor.numel() * tensor.element_size() for tensor in self._remainder.x.values())
        return active_tokens + remainder_tokens, active_bytes + remainder_bytes

    def _enforce_byte_budget(self, *, extra: Mapping[str, Tensor] | None = None) -> None:
        if self.max_buffer_bytes is None:
            return
        _, retained_bytes = self._backlog()
        if extra is not None and self._active is None:
            retained_bytes = max(
                retained_bytes,
                sum(self.buffer_tokens * tensor.shape[1] * tensor.element_size() for tensor in extra.values()),
            )
        if retained_bytes > self.max_buffer_bytes:
            raise MemoryError(
                f"multi-layer activation buffer exceeds max_buffer_bytes: {retained_bytes} > {self.max_buffer_bytes}"
            )
