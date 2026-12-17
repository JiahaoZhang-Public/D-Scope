"""Activation stream contracts."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

from torch import Tensor


@dataclass(frozen=True)
class ActivationBatch:
    """A flattened token-vector activation batch."""

    x: Tensor
    metadata: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        """Return the design-document dictionary representation."""
        return {"x": self.x, "metadata": self.metadata}


class ActivationStream(Protocol):
    """Generic SAE activation source."""

    def next_batch(self, batch_size_tokens: int) -> dict[str, Any]:
        """Return `{"x": Tensor[batch_size_tokens, hidden_dim], "metadata": dict}`."""
