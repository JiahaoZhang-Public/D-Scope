"""Monosemanticity score helpers."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as functional
from torch import Tensor


@dataclass(frozen=True)
class MonosemanticityConfig:
    """Configuration for activation-space monosemanticity estimation."""

    enabled: bool = True
    max_tokens: int = 8192
    max_features: int = 128
    top_units: int = 16
    min_units: int = 2
    eps: float = 1e-8


@dataclass(frozen=True)
class MonosemanticityMetrics:
    """Scalar MS metrics."""

    ms: float
    feature_count: int
    token_count: int


def compute_activation_ms(
    embeddings: Tensor,
    activations: Tensor,
    config: MonosemanticityConfig,
) -> MonosemanticityMetrics:
    """Compute activation-space MS from top SAE feature activations.

    This follows the weighted pairwise cosine form in the MS reference, using
    validation activation vectors as the unit embeddings. Text/local/global MS
    can reuse the same score with external embeddings.
    """
    if not config.enabled or embeddings.numel() == 0 or activations.numel() == 0:
        return MonosemanticityMetrics(ms=float("nan"), feature_count=0, token_count=0)
    if embeddings.ndim != 2 or activations.ndim != 2:
        raise ValueError("MS expects [tokens, dim] embeddings and activations")
    if embeddings.shape[0] != activations.shape[0]:
        raise ValueError("MS embeddings and activations must have the same tokens")
    if config.top_units < config.min_units:
        raise ValueError("top_units must be >= min_units")
    if config.min_units < 2:
        raise ValueError("min_units must be at least 2")

    token_count = min(config.max_tokens, embeddings.shape[0])
    embeddings = embeddings[:token_count].float()
    activations = activations[:token_count].float().clamp_min(0.0)
    feature_mass = activations.sum(dim=0)
    active_feature_count = int((feature_mass > 0).sum().detach().cpu().item())
    if active_feature_count == 0:
        return MonosemanticityMetrics(ms=float("nan"), feature_count=0, token_count=0)

    feature_count = min(config.max_features, active_feature_count)
    selected_features = torch.topk(feature_mass, k=feature_count).indices
    selected_acts = activations[:, selected_features]
    top_units = min(config.top_units, token_count)
    top_values, top_indices = torch.topk(selected_acts, k=top_units, dim=0)
    valid_features = (top_values > 0).sum(dim=0) >= config.min_units
    if not bool(valid_features.any()):
        return MonosemanticityMetrics(ms=float("nan"), feature_count=0, token_count=0)

    top_values = top_values[:, valid_features].transpose(0, 1)
    top_indices = top_indices[:, valid_features].transpose(0, 1)
    selected_mass = feature_mass[selected_features][valid_features]
    normalized_embeddings = functional.normalize(embeddings, dim=1, eps=config.eps)
    feature_embeddings = normalized_embeddings[top_indices]
    pairwise_cosine = torch.bmm(
        feature_embeddings,
        feature_embeddings.transpose(1, 2),
    )
    weights = _minmax_unit_weights(top_values, eps=config.eps)
    pairwise_weights = weights.unsqueeze(2) * weights.unsqueeze(1)
    off_diagonal = ~torch.eye(
        pairwise_weights.shape[-1],
        dtype=torch.bool,
        device=pairwise_weights.device,
    )
    pairwise_weights = pairwise_weights * off_diagonal.unsqueeze(0)
    denominator = pairwise_weights.sum(dim=(1, 2))
    feature_scores = (pairwise_weights * pairwise_cosine).sum(dim=(1, 2)) / (denominator + config.eps)
    feature_valid = denominator > config.eps
    if not bool(feature_valid.any()):
        return MonosemanticityMetrics(ms=float("nan"), feature_count=0, token_count=0)

    feature_scores = feature_scores[feature_valid]
    selected_mass = selected_mass[feature_valid].clamp_min(config.eps)
    ms = (feature_scores * selected_mass).sum() / selected_mass.sum()
    return MonosemanticityMetrics(
        ms=float(ms.detach().cpu().item()),
        feature_count=int(feature_scores.shape[0]),
        token_count=token_count,
    )


def _minmax_unit_weights(values: Tensor, *, eps: float) -> Tensor:
    """Normalize activation strengths per feature into [0, 1]."""
    minimum = values.min(dim=1, keepdim=True).values
    maximum = values.max(dim=1, keepdim=True).values
    return (values - minimum) / (maximum - minimum + eps)
