"""Activation normalization."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Literal

import torch
from torch import Tensor

NormalizationType = Literal[
    "mean_scalar_norm",
    "mean_std",
    "rms",
    "mean_center",
    "layernorm_sqrt_d",
    "none",
]
CenterEstimator = Literal["mean", "geometric_median"]


def uses_raw_activation_space(normalization_type: NormalizationType) -> bool:
    """Whether the SAE should reconstruct raw activation space directly."""
    return normalization_type in {"none", "mean_center"}


@dataclass(frozen=True)
class NormalizerConfig:
    """Normalizer configuration."""

    type: NormalizationType = "mean_scalar_norm"
    eps: float = 1e-6
    center: CenterEstimator = "mean"
    geometric_median_max_iter: int = 128
    geometric_median_tol: float = 1e-5

    def as_dict(self) -> dict[str, float | int | str]:
        """Return serializable config."""
        return asdict(self)


class ActivationNormalizer:
    """Fit and apply activation normalization statistics."""

    def __init__(self, config: NormalizerConfig | None = None) -> None:
        self.config = config or NormalizerConfig()
        self.mean: Tensor | None = None
        self.scale: Tensor | None = None
        self.raw_mean: Tensor | None = None
        self.raw_std: Tensor | None = None
        self.outlier_severity_gamma: float | None = None
        self.n_samples = 0

    @property
    def fitted(self) -> bool:
        """Whether normalization statistics are available."""
        return self.config.type in {"layernorm_sqrt_d", "none"} or self.scale is not None

    def fit(self, x: Tensor) -> None:
        """Fit normalization statistics from `[tokens, hidden]` activations."""
        if x.ndim != 2:
            raise ValueError("normalizer expects [tokens, hidden] activations")
        self.n_samples = x.shape[0]
        self.raw_mean = x.mean(dim=0)
        self.raw_std = x.std(dim=0, unbiased=False)
        raw_std_norm = self.raw_std.norm().clamp_min(self.config.eps)
        self.outlier_severity_gamma = float((self.raw_mean.norm() / raw_std_norm).detach().cpu().item())
        if self.config.type == "none":
            self.mean = torch.zeros(x.shape[1], dtype=x.dtype, device=x.device)
            self.scale = torch.ones(1, dtype=x.dtype, device=x.device)
        elif self.config.type == "mean_scalar_norm":
            self.mean = self._fit_center(x)
            centered = x - self.mean
            self.scale = centered.norm(dim=1).mean().clamp_min(self.config.eps).reshape(1)
        elif self.config.type == "mean_std":
            self.mean = self._fit_center(x)
            self.scale = x.std(dim=0, unbiased=False).clamp_min(self.config.eps)
        elif self.config.type == "rms":
            self.mean = torch.zeros(x.shape[1], dtype=x.dtype, device=x.device)
            self.scale = x.square().mean().sqrt().clamp_min(self.config.eps).reshape(1)
        elif self.config.type == "mean_center":
            self.mean = self._fit_center(x)
            self.scale = torch.ones(1, dtype=x.dtype, device=x.device)
        elif self.config.type == "layernorm_sqrt_d":
            self.mean = torch.zeros(x.shape[1], dtype=x.dtype, device=x.device)
            self.scale = torch.full(
                (1,),
                math.sqrt(x.shape[1]),
                dtype=x.dtype,
                device=x.device,
            )
        else:
            raise ValueError(f"unsupported normalization type: {self.config.type}")

    def transform(self, x: Tensor) -> Tensor:
        """Normalize activations."""
        if not self.fitted:
            raise RuntimeError("normalizer is not fitted")
        if self.config.type == "none":
            return x
        if self.config.type == "layernorm_sqrt_d":
            centered = x - x.mean(dim=-1, keepdim=True)
            variance = centered.square().mean(dim=-1, keepdim=True)
            return centered * torch.rsqrt(variance + self.config.eps) * math.sqrt(x.shape[-1])
        assert self.mean is not None
        assert self.scale is not None
        return (x - self.mean.to(x.device)) / self.scale.to(x.device)

    def inverse(self, x_norm: Tensor) -> Tensor:
        """Invert normalization."""
        if not self.fitted:
            raise RuntimeError("normalizer is not fitted")
        if self.config.type == "none":
            return x_norm
        if self.config.type == "layernorm_sqrt_d":
            raise RuntimeError("layernorm_sqrt_d transform is not invertible")
        assert self.mean is not None
        assert self.scale is not None
        return x_norm * self.scale.to(x_norm.device) + self.mean.to(x_norm.device)

    def state_dict(self) -> dict[str, object]:
        """Return checkpointable normalizer state."""
        return {
            "config": self.config.as_dict(),
            "mean": None if self.mean is None else self.mean.detach().cpu(),
            "scale": None if self.scale is None else self.scale.detach().cpu(),
            "raw_mean": None if self.raw_mean is None else self.raw_mean.detach().cpu(),
            "raw_std": None if self.raw_std is None else self.raw_std.detach().cpu(),
            "outlier_severity_gamma": self.outlier_severity_gamma,
            "n_samples": self.n_samples,
        }

    @classmethod
    def from_state_dict(cls, state: dict[str, object]) -> ActivationNormalizer:
        """Restore a normalizer from checkpoint state."""
        config = NormalizerConfig(**state["config"])  # type: ignore[arg-type]
        normalizer = cls(config)
        normalizer.mean = state["mean"]  # type: ignore[assignment]
        normalizer.scale = state["scale"]  # type: ignore[assignment]
        normalizer.raw_mean = state.get("raw_mean")  # type: ignore[assignment]
        normalizer.raw_std = state.get("raw_std")  # type: ignore[assignment]
        gamma = state.get("outlier_severity_gamma")
        if isinstance(gamma, int | float):
            normalizer.outlier_severity_gamma = float(gamma)
        n_samples = state["n_samples"]
        if not isinstance(n_samples, int):
            raise TypeError("normalizer n_samples must be an integer")
        normalizer.n_samples = n_samples
        return normalizer

    def input_statistics(self) -> dict[str, float | int | str | None]:
        """Return scalar activation statistics for run metadata."""
        mean_norm = None
        std_norm = None
        center_norm = None
        center_cosine_to_raw_mean = None
        if self.raw_mean is not None:
            mean_norm = float(self.raw_mean.norm().detach().cpu().item())
        if self.raw_std is not None:
            std_norm = float(self.raw_std.norm().detach().cpu().item())
        if self.mean is not None:
            center_norm = float(self.mean.norm().detach().cpu().item())
        if self.raw_mean is not None and self.mean is not None:
            denominator = (self.raw_mean.norm() * self.mean.norm()).clamp_min(self.config.eps)
            center_cosine_to_raw_mean = float(((self.raw_mean * self.mean).sum() / denominator).detach().cpu().item())
        return {
            "calibration_tokens": self.n_samples,
            "normalization_type": self.config.type,
            "center_estimator": self.config.center,
            "activation_mean_norm": mean_norm,
            "activation_std_norm": std_norm,
            "activation_center_norm": center_norm,
            "center_cosine_to_arithmetic_mean": center_cosine_to_raw_mean,
            "outlier_severity_gamma": self.outlier_severity_gamma,
        }

    def _fit_center(self, x: Tensor) -> Tensor:
        """Estimate a dataset/layer-level activation center."""
        if self.config.center == "mean":
            return x.mean(dim=0)
        if self.config.center == "geometric_median":
            return self._geometric_median(x)
        raise ValueError(f"unsupported center estimator: {self.config.center}")

    def _geometric_median(self, x: Tensor) -> Tensor:
        """Estimate the geometric median with Weiszfeld iterations."""
        center = x.mean(dim=0)
        for _ in range(self.config.geometric_median_max_iter):
            distances = (x - center).norm(dim=1).clamp_min(self.config.eps)
            weights = distances.reciprocal()
            next_center = (x * weights.unsqueeze(1)).sum(dim=0) / weights.sum()
            delta = (next_center - center).norm()
            tolerance = self.config.geometric_median_tol * center.norm().clamp_min(1.0)
            center = next_center
            if bool(delta <= tolerance):
                break
        return center
