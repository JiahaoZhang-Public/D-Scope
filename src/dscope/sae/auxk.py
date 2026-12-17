"""AuxK loss and dead-feature tracking."""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import torch
import torch.nn.functional as functional
from torch import Tensor


def compute_auxk_loss(
    *,
    preacts: Tensor,
    residual: Tensor,
    decoder_weight: Tensor,
    dead_feature_mask: Tensor | None,
    auxk_k: int,
) -> Tensor:
    """Compute an auxiliary reconstruction loss over dead features.

    The loss uses positive activations from currently dead features to
    reconstruct the detached residual. If no features are dead, the returned
    scalar is zero on the correct device.
    """
    if dead_feature_mask is None or not bool(dead_feature_mask.any()):
        return preacts.new_zeros(())
    dead_indices = dead_feature_mask.nonzero(as_tuple=False).flatten()
    dead_preacts = functional.relu(preacts[:, dead_indices])
    k = min(auxk_k, dead_preacts.shape[1])
    if k == 0:
        return preacts.new_zeros(())
    top_values, top_local_indices = torch.topk(dead_preacts, k=k, dim=-1)
    aux_acts = torch.zeros_like(dead_preacts)
    aux_acts.scatter_(dim=-1, index=top_local_indices, src=top_values)
    dead_decoder = decoder_weight[:, dead_indices]
    aux_reconstruction = aux_acts @ dead_decoder.transpose(0, 1)
    return functional.mse_loss(aux_reconstruction, residual)


@dataclass
class DeadFeatureStats:
    """Serializable dead-feature tracking summary."""

    dead_count: int
    dead_ratio: float
    tokens_seen: int
    activation_frequency: list[float]


class DeadFeatureTracker:
    """Track feature use and mark features dead after an inactivity window."""

    def __init__(
        self,
        n_features: int,
        *,
        examples_until_dead: int,
        device: torch.device | str = "cpu",
    ) -> None:
        if n_features <= 0:
            raise ValueError("n_features must be positive")
        if examples_until_dead <= 0:
            raise ValueError("examples_until_dead must be positive")
        self.n_features = n_features
        self.examples_until_dead = examples_until_dead
        self.tokens_seen = 0
        self.last_active_at = torch.zeros(n_features, dtype=torch.long, device=device)
        self.activation_counts = torch.zeros(n_features, dtype=torch.long, device=device)

    @property
    def dead_mask(self) -> Tensor:
        """Boolean mask for currently dead features."""
        if self.tokens_seen < self.examples_until_dead:
            return torch.zeros(self.n_features, dtype=torch.bool, device=self.last_active_at.device)
        return (self.tokens_seen - self.last_active_at) >= self.examples_until_dead  # type: ignore[no-any-return, unused-ignore]

    def update(self, active_feature_indices: Tensor, *, batch_tokens: int) -> None:
        """Update counters from active feature IDs of any shape."""
        if batch_tokens <= 0:
            raise ValueError("batch_tokens must be positive")
        self.tokens_seen += batch_tokens
        if active_feature_indices.numel() == 0:
            return
        flattened = active_feature_indices.reshape(-1).to(self.activation_counts.device)
        counts = torch.bincount(flattened, minlength=self.n_features)
        active = counts.nonzero(as_tuple=False).flatten()
        self.last_active_at[active] = self.tokens_seen
        self.activation_counts.add_(counts)

    def update_from_activations(self, acts: Tensor) -> None:
        """Update counters from dense positive activations `[tokens, features]`."""
        if acts.ndim != 2 or acts.shape[1] != self.n_features:
            raise ValueError("acts must be shaped [tokens, n_features]")
        batch_tokens = int(acts.shape[0])
        if batch_tokens <= 0:
            raise ValueError("activation batch must contain at least one token")
        self.tokens_seen += batch_tokens
        counts = (acts > 0).sum(dim=0, dtype=torch.long).to(self.activation_counts.device)
        active = counts.nonzero(as_tuple=False).flatten()
        self.last_active_at[active] = self.tokens_seen
        self.activation_counts.add_(counts)

    def summary(self, *, include_activation_frequency: bool = True) -> DeadFeatureStats:
        """Return dead feature counts and activation frequencies."""
        dead_mask = self.dead_mask
        frequency: list[float] = []
        if include_activation_frequency:
            denominator = max(self.tokens_seen, 1)
            frequency = (self.activation_counts.float() / denominator).detach().cpu().tolist()
        dead_count = int(dead_mask.sum().item())
        return DeadFeatureStats(
            dead_count=dead_count,
            dead_ratio=dead_count / self.n_features,
            tokens_seen=self.tokens_seen,
            activation_frequency=frequency,
        )

    def state_dict(self) -> dict[str, object]:
        """Return serializable tracker state."""
        return {
            "n_features": self.n_features,
            "examples_until_dead": self.examples_until_dead,
            "tokens_seen": self.tokens_seen,
            "last_active_at": self.last_active_at.detach().cpu(),
            "activation_counts": self.activation_counts.detach().cpu(),
        }

    def load_state_dict(self, state: dict[str, object]) -> None:
        """Load tracker state."""
        self.tokens_seen = int(cast(int, state["tokens_seen"]))
        self.last_active_at.copy_(cast(Tensor, state["last_active_at"]))
        self.activation_counts.copy_(cast(Tensor, state["activation_counts"]))
