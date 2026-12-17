"""High-activation evidence tracking: per-feature top units and top unique-image evidence.

``FeatureTopTracker`` streams ``[tokens, features]`` SAE activations and keeps,
for every feature, its top activations with their sample and token indices,
plus the feature's activation mass and positive count. ``stable_top_evidence``
ranks per-image feature maxima into each feature's top unique images.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

__all__ = ["FeatureTopTracker", "FeatureTopUnits", "stable_top_evidence"]


@dataclass
class FeatureTopUnits:
    """Top activating units for SAE features."""

    feature_indices: Tensor
    values: Tensor
    sample_indices: Tensor
    token_indices: Tensor
    feature_mass: Tensor
    activation_count: Tensor
    token_count: int

    def take_prefix(self, count: int) -> FeatureTopUnits:
        """Return the first `count` selected features."""
        if count <= 0:
            raise ValueError("count must be positive")
        count = min(count, int(self.values.shape[0]))
        return FeatureTopUnits(
            feature_indices=self.feature_indices[:count],
            values=self.values[:count],
            sample_indices=self.sample_indices[:count],
            token_indices=self.token_indices[:count],
            feature_mass=self.feature_mass[:count],
            activation_count=self.activation_count[:count],
            token_count=self.token_count,
        )

    def select_features(self, *, max_features: int, min_units: int) -> FeatureTopUnits:
        """Return top-mass features with enough positive units."""
        if max_features <= 0:
            raise ValueError("max_features must be positive")
        valid = (self.values > 0).sum(dim=1) >= min_units
        valid &= self.feature_mass > 0
        valid_indices = valid.nonzero(as_tuple=False).flatten()
        if valid_indices.numel() == 0:
            empty_shape = (0, self.values.shape[1])
            return FeatureTopUnits(
                feature_indices=self.feature_indices.new_empty((0,)),
                values=self.values.new_empty(empty_shape),
                sample_indices=self.sample_indices.new_empty(empty_shape),
                token_indices=self.token_indices.new_empty(empty_shape),
                feature_mass=self.feature_mass.new_empty((0,)),
                activation_count=self.activation_count.new_empty((0,)),
                token_count=self.token_count,
            )
        selected_count = min(max_features, int(valid_indices.numel()))
        selected_local = torch.topk(
            self.feature_mass[valid_indices],
            k=selected_count,
        ).indices
        selected = valid_indices[selected_local]
        return FeatureTopUnits(
            feature_indices=self.feature_indices[selected],
            values=self.values[selected],
            sample_indices=self.sample_indices[selected],
            token_indices=self.token_indices[selected],
            feature_mass=self.feature_mass[selected],
            activation_count=self.activation_count[selected],
            token_count=self.token_count,
        )


class FeatureTopTracker:
    """Streaming tracker for per-feature top SAE activations."""

    def __init__(self, *, n_features: int, top_units: int, device: torch.device) -> None:
        if n_features <= 0:
            raise ValueError("n_features must be positive")
        if top_units <= 0:
            raise ValueError("top_units must be positive")
        self.n_features = n_features
        self.top_units = top_units
        self.device = device
        self.values = torch.full((n_features, top_units), -torch.inf, device=device)
        self.sample_indices = torch.full(
            (n_features, top_units),
            -1,
            dtype=torch.long,
            device=device,
        )
        self.token_indices = torch.full(
            (n_features, top_units),
            -1,
            dtype=torch.long,
            device=device,
        )
        self.feature_mass = torch.zeros(n_features, device=device)
        self.activation_count = torch.zeros(n_features, dtype=torch.long, device=device)
        self.token_count = 0

    @torch.no_grad()
    def update(
        self,
        activations: Tensor,
        *,
        sample_indices: Tensor,
        token_indices: Tensor,
    ) -> None:
        """Update top units from `[tokens, features]` SAE activations."""
        if activations.ndim != 2:
            raise ValueError("activations must have shape [tokens, features]")
        if activations.shape[1] != self.n_features:
            raise ValueError(f"feature dimension mismatch: {activations.shape[1]} != {self.n_features}")
        if sample_indices.shape[0] != activations.shape[0]:
            raise ValueError("sample_indices length must match activations")
        if token_indices.shape[0] != activations.shape[0]:
            raise ValueError("token_indices length must match activations")

        positive = activations.detach().float().clamp_min(0)
        self.feature_mass += positive.sum(dim=0)
        self.activation_count += (positive > 0).sum(dim=0)
        self.token_count += int(positive.shape[0])
        if positive.shape[0] == 0:
            return

        k = min(self.top_units, positive.shape[0])
        chunk_values, row_indices = torch.topk(positive, k=k, dim=0)
        chunk_values = chunk_values.transpose(0, 1)
        chunk_samples = sample_indices.to(self.device)[row_indices].transpose(0, 1)
        chunk_tokens = token_indices.to(self.device)[row_indices].transpose(0, 1)

        candidate_values = torch.cat([self.values, chunk_values], dim=1)
        candidate_samples = torch.cat([self.sample_indices, chunk_samples], dim=1)
        candidate_tokens = torch.cat([self.token_indices, chunk_tokens], dim=1)
        merged_values, selected = torch.topk(
            candidate_values,
            k=self.top_units,
            dim=1,
        )
        self.values = merged_values
        self.sample_indices = torch.gather(candidate_samples, dim=1, index=selected)
        self.token_indices = torch.gather(candidate_tokens, dim=1, index=selected)

    def snapshot(self) -> FeatureTopUnits:
        """Return a CPU snapshot of tracked top units."""
        return FeatureTopUnits(
            feature_indices=torch.arange(self.n_features),
            values=self.values.detach().cpu(),
            sample_indices=self.sample_indices.detach().cpu(),
            token_indices=self.token_indices.detach().cpu(),
            feature_mass=self.feature_mass.detach().cpu(),
            activation_count=self.activation_count.detach().cpu(),
            token_count=self.token_count,
        )


def stable_top_evidence(
    maxima: Tensor,
    token_indices: Tensor,
    *,
    top_units: int,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Return deterministic top-image evidence for each eligible feature.

    ``maxima`` and ``token_indices`` are ``[images, features]`` per-image maxima
    and their argmax tokens. A feature is eligible when at least ``top_units``
    images have a positive maximum. Returns ``(eligible_feature_ids, scores,
    image_indices, token_indices)``, the last three ``[eligible, top_units]`` in
    descending order (stable sort, so ties keep the lower image index first).
    """
    if maxima.ndim != 2 or token_indices.shape != maxima.shape:
        raise ValueError("maxima and token indices must be matching [images, features]")
    if not 1 < top_units <= maxima.shape[0]:
        raise ValueError("top_units must be in [2, image_count]")
    positive_counts = (maxima > 0).sum(dim=0)
    eligible = torch.nonzero(positive_counts >= top_units, as_tuple=False).flatten()
    if eligible.numel() == 0:
        return (
            eligible,
            maxima.new_empty((0, top_units)),
            torch.empty((0, top_units), dtype=torch.long),
            torch.empty((0, top_units), dtype=torch.long),
        )
    selected = maxima[:, eligible]
    order = torch.argsort(selected, dim=0, descending=True, stable=True)[:top_units].transpose(0, 1)
    scores = selected.gather(0, order.transpose(0, 1)).transpose(0, 1)
    selected_tokens = token_indices[:, eligible].gather(0, order.transpose(0, 1)).transpose(0, 1)
    return eligible, scores, order, selected_tokens
