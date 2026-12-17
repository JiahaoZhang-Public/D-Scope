from __future__ import annotations

import pytest
import torch

from dscope.train.streams import DoubleBufferActivationStream, flatten_activation


def test_flatten_activation_handles_visual_and_text_shapes() -> None:
    visual = torch.zeros(2, 4, 3)
    text = torch.zeros(2, 5, 7)

    assert flatten_activation(visual).shape == (8, 3)
    assert flatten_activation(text).shape == (10, 7)


def test_double_buffer_returns_requested_batch_size_and_metadata() -> None:
    counter = {"value": 0}

    def producer() -> dict[str, object]:
        start = counter["value"]
        counter["value"] += 6
        x = torch.arange(start, start + 6, dtype=torch.float32).reshape(2, 3, 1)
        return {"x": x, "metadata": {"start": start}}

    stream = DoubleBufferActivationStream(producer, buffer_tokens=8, seed=0, shuffle=False)
    batch = stream.next_batch(5)
    next_batch = stream.next_batch(5)

    assert batch["x"].shape == (5, 1)
    assert next_batch["x"].shape == (5, 1)
    assert batch["metadata"]["source"] == "double_buffer"
    assert batch["metadata"]["refills"] == 1
    assert next_batch["metadata"]["refills"] == 2
    assert batch["metadata"]["refill_happened"] is True
    assert next_batch["metadata"]["refill_happened"] is True
    assert batch["metadata"]["refill_count_delta"] == 1


def test_double_buffer_marks_batches_without_refill() -> None:
    stream = DoubleBufferActivationStream(
        lambda: torch.zeros(8, 2),
        buffer_tokens=8,
        seed=0,
        shuffle=False,
    )

    first = stream.next_batch(4)
    second = stream.next_batch(4)

    assert first["metadata"]["refill_happened"] is True
    assert second["metadata"]["refill_happened"] is False
    assert second["metadata"]["refill_seconds"] == 0.0


def test_double_buffer_shuffle_is_seeded() -> None:
    def make_stream() -> DoubleBufferActivationStream:
        value = {"start": 0}

        def producer() -> torch.Tensor:
            start = value["start"]
            value["start"] += 4
            return torch.arange(start, start + 4, dtype=torch.float32).reshape(4, 1)

        return DoubleBufferActivationStream(producer, buffer_tokens=8, seed=123, shuffle=True)

    first = make_stream().next_batch(8)["x"]
    second = make_stream().next_batch(8)["x"]

    assert torch.equal(first, second)
    assert not torch.equal(first, torch.arange(8, dtype=torch.float32).reshape(8, 1))


def test_double_buffer_shuffle_indices_stay_on_activation_device() -> None:
    stream = DoubleBufferActivationStream(
        lambda: torch.arange(8, dtype=torch.float32).reshape(8, 1),
        buffer_tokens=8,
        seed=123,
        shuffle=True,
    )

    order = stream._shuffle_order(torch.zeros(8, 1))

    assert order.device.type == "cpu"
    assert sorted(order.tolist()) == list(range(8))


def test_double_buffer_preserves_producer_overflow() -> None:
    counter = {"start": 0, "calls": 0}

    def producer() -> torch.Tensor:
        start = counter["start"]
        counter["start"] += 6
        counter["calls"] += 1
        return torch.arange(start, start + 6, dtype=torch.float32).reshape(6, 1)

    stream = DoubleBufferActivationStream(producer, buffer_tokens=4, shuffle=False)

    first = stream.next_batch(4)
    second = stream.next_batch(4)

    assert first["x"].flatten().tolist() == [0.0, 1.0, 2.0, 3.0]
    assert second["x"].flatten().tolist() == [4.0, 5.0, 6.0, 7.0]
    assert first["metadata"]["producer_remainder_tokens"] == 2
    assert second["metadata"]["producer_remainder_tokens"] == 4
    assert first["metadata"]["buffer_backlog_bytes"] == 8
    assert first["metadata"]["buffer_max_backlog_bytes"] == 8
    assert counter["calls"] == 2


def test_double_buffer_enforces_dtype_and_byte_budget() -> None:
    stream = DoubleBufferActivationStream(
        lambda: torch.zeros(8, 3, dtype=torch.float32),
        buffer_tokens=8,
        shuffle=False,
        storage_dtype="bf16",
        max_buffer_bytes=48,
    )

    batch = stream.next_batch(8)

    assert batch["x"].dtype == torch.bfloat16
    assert batch["metadata"]["buffer_capacity_bytes"] == 48
    assert batch["metadata"]["buffer_storage_dtype"] == "torch.bfloat16"

    too_small = DoubleBufferActivationStream(
        lambda: torch.zeros(8, 3, dtype=torch.float32),
        buffer_tokens=8,
        storage_dtype="bf16",
        max_buffer_bytes=47,
    )
    with pytest.raises(MemoryError, match="max_buffer_bytes"):
        too_small.next_batch(8)

    overflow = DoubleBufferActivationStream(
        lambda: torch.zeros(16, 3, dtype=torch.float32),
        buffer_tokens=8,
        storage_dtype="bf16",
        max_buffer_bytes=64,
    )
    with pytest.raises(MemoryError, match="producer remainder"):
        overflow.next_batch(8)
