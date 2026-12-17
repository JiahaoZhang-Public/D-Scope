"""SAE reconstruction evaluation."""

from __future__ import annotations

import torch
from torch import Tensor

from dscope.evaluate.metrics import ReconstructionMetrics, compute_reconstruction_metrics
from dscope.sae.normalize import ActivationNormalizer, uses_raw_activation_space
from dscope.sae.topk import TopKSAE


@torch.no_grad()
def evaluate_reconstruction(
    sae: TopKSAE,
    normalizer: ActivationNormalizer,
    x: Tensor,
) -> ReconstructionMetrics:
    """Evaluate SAE reconstruction in the run's trained input space."""
    x_model = x.float() if uses_raw_activation_space(normalizer.config.type) else normalizer.transform(x.float())
    output = sae(x_model)
    return compute_reconstruction_metrics(output.x_hat, x_model)
