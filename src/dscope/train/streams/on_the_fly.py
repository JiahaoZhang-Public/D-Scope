"""On-the-fly activation stream wrapper."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from torch import Tensor

from dscope.train.streams.base import ActivationBatch
from dscope.train.streams.double_buffer import coerce_activation_batch


class OnTheFlyActivationStream:
    """Activation stream backed by a callable producer."""

    def __init__(self, producer: Callable[[], Tensor | ActivationBatch | dict[str, Any]]) -> None:
        self.producer = producer

    def next_batch(self, batch_size_tokens: int) -> dict[str, Any]:
        """Return a producer batch, truncating to the requested token count."""
        if batch_size_tokens <= 0:
            raise ValueError("batch_size_tokens must be positive")
        batch = coerce_activation_batch(self.producer())
        if batch.x.shape[0] < batch_size_tokens:
            raise ValueError(
                f"producer returned {batch.x.shape[0]} tokens, requested {batch_size_tokens}",
            )
        return ActivationBatch(
            x=batch.x[:batch_size_tokens],
            metadata={**batch.metadata, "source": "on_the_fly"},
        ).as_dict()
