from __future__ import annotations

import pytest
import torch

from dscope.train.streams import MultiLayerActivationStream


def test_multi_layer_stream_preserves_alignment_and_overflow() -> None:
    state = {"start": 0}

    def producer() -> dict[str, object]:
        start = state["start"]
        state["start"] += 6
        tokens = torch.arange(start, start + 6, dtype=torch.float32).reshape(6, 1)
        return {
            "x": {"early": tokens, "late": tokens + 100},
            "metadata": {"start": start},
        }

    stream = MultiLayerActivationStream(
        producer,
        activation_names=["early", "late"],
        buffer_tokens=4,
        shuffle=False,
    )

    first = stream.next_batch(4)
    second = stream.next_batch(4)

    assert first["x"]["early"].flatten().tolist() == [0, 1, 2, 3]
    assert first["x"]["late"].flatten().tolist() == [100, 101, 102, 103]
    assert second["x"]["early"].flatten().tolist() == [4, 5, 6, 7]
    assert second["x"]["late"].flatten().tolist() == [104, 105, 106, 107]
    assert first["metadata"]["buffer_backlog_tokens"] == 2


def test_multi_layer_stream_uses_one_shared_shuffle() -> None:
    base = torch.arange(8, dtype=torch.float32).reshape(8, 1)
    stream = MultiLayerActivationStream(
        lambda: {"a": base, "b": base + 100},
        activation_names=["a", "b"],
        buffer_tokens=8,
        seed=7,
        shuffle=True,
    )

    batch = stream.next_batch(8)["x"]

    assert torch.equal(batch["b"] - batch["a"], torch.full((8, 1), 100.0))
    assert not torch.equal(batch["a"], base)


def test_multi_layer_stream_applies_storage_dtype_and_total_byte_limit() -> None:
    stream = MultiLayerActivationStream(
        lambda: {"a": torch.zeros(8, 3), "b": torch.zeros(8, 5)},
        activation_names=["a", "b"],
        buffer_tokens=8,
        shuffle=False,
        storage_dtype="bf16",
        max_buffer_bytes=128,
    )

    batch = stream.next_batch(8)

    assert batch["x"]["a"].dtype == torch.bfloat16
    assert batch["x"]["b"].dtype == torch.bfloat16
    assert batch["metadata"]["buffer_capacity_bytes"] == 128

    too_small = MultiLayerActivationStream(
        lambda: {"a": torch.zeros(8, 3), "b": torch.zeros(8, 5)},
        activation_names=["a", "b"],
        buffer_tokens=8,
        storage_dtype="bf16",
        max_buffer_bytes=127,
    )
    with pytest.raises(MemoryError, match="max_buffer_bytes"):
        too_small.next_batch(8)


def test_multi_layer_stream_rejects_misaligned_or_missing_activations() -> None:
    misaligned = MultiLayerActivationStream(
        lambda: {"a": torch.zeros(4, 2), "b": torch.zeros(5, 2)},
        activation_names=["a", "b"],
        buffer_tokens=4,
    )
    with pytest.raises(ValueError, match="same aligned token count"):
        misaligned.next_batch(4)

    missing = MultiLayerActivationStream(
        lambda: {"a": torch.zeros(4, 2)},
        activation_names=["a", "b"],
        buffer_tokens=4,
    )
    with pytest.raises(ValueError, match="activation names changed"):
        missing.next_batch(4)
