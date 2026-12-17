"""Reconstruction metric helpers."""

from __future__ import annotations

from dataclasses import asdict, dataclass

from torch import Tensor

from dscope.sae.losses import explained_variance, mse_loss


@dataclass(frozen=True)
class ReconstructionMetrics:
    """Reconstruction metrics for SAE validation."""

    mse: float
    explained_variance: float

    def as_dict(self) -> dict[str, float]:
        """Return serializable metrics."""
        return asdict(self)


def compute_reconstruction_metrics(x_hat: Tensor, x: Tensor) -> ReconstructionMetrics:
    """Compute MSE and explained variance."""
    return ReconstructionMetrics(
        mse=float(mse_loss(x_hat, x).detach().cpu().item()),
        explained_variance=float(explained_variance(x_hat, x).detach().cpu().item()),
    )
