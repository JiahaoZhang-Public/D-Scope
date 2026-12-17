"""JumpReLU sparse autoencoder with rectangle-kernel straight-through estimators."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import cast

import torch
import torch.nn.functional as functional
from torch import Tensor, nn

from dscope.sae.base import SAEOutput


def _rectangle(x: Tensor) -> Tensor:
    return ((x > -0.5) & (x < 0.5)).to(x.dtype)


class _StepFunction(torch.autograd.Function):
    @staticmethod
    def forward(x: Tensor, threshold: Tensor, bandwidth: float) -> Tensor:
        del bandwidth
        return (x > threshold).to(x.dtype)

    @staticmethod
    def setup_context(ctx: object, inputs: tuple[Tensor, Tensor, float], output: Tensor) -> None:
        del output
        x, threshold, bandwidth = inputs
        ctx.save_for_backward(x, threshold)  # type: ignore[attr-defined]
        ctx.bandwidth = bandwidth  # type: ignore[attr-defined]

    @staticmethod
    def backward(ctx: object, output_grad: Tensor) -> tuple[Tensor, Tensor, None]:
        x, threshold = ctx.saved_tensors  # type: ignore[attr-defined]
        bandwidth = float(ctx.bandwidth)  # type: ignore[attr-defined]
        x_grad = torch.zeros_like(x)
        threshold_grad = -(1.0 / bandwidth) * _rectangle((x - threshold) / bandwidth) * output_grad
        return x_grad, threshold_grad, None


class _JumpReLUFunction(torch.autograd.Function):
    @staticmethod
    def forward(x: Tensor, threshold: Tensor, bandwidth: float) -> Tensor:
        del bandwidth
        return x * (x > threshold).to(x.dtype)

    @staticmethod
    def setup_context(ctx: object, inputs: tuple[Tensor, Tensor, float], output: Tensor) -> None:
        del output
        x, threshold, bandwidth = inputs
        ctx.save_for_backward(x, threshold)  # type: ignore[attr-defined]
        ctx.bandwidth = bandwidth  # type: ignore[attr-defined]

    @staticmethod
    def backward(ctx: object, output_grad: Tensor) -> tuple[Tensor, Tensor, None]:
        x, threshold = ctx.saved_tensors  # type: ignore[attr-defined]
        bandwidth = float(ctx.bandwidth)  # type: ignore[attr-defined]
        active = (x > threshold).to(x.dtype)
        x_grad = active * output_grad
        threshold_grad = -(threshold / bandwidth) * _rectangle((x - threshold) / bandwidth) * output_grad
        return x_grad, threshold_grad, None


def heaviside_step(x: Tensor, threshold: Tensor, *, bandwidth: float) -> Tensor:
    """Heaviside step with the paper's threshold-only rectangle-kernel STE."""
    return cast(Tensor, _StepFunction.apply(x, threshold, bandwidth))  # type: ignore[no-untyped-call, unused-ignore]


def jump_relu(x: Tensor, threshold: Tensor, *, bandwidth: float) -> Tensor:
    """JumpReLU with the paper's rectangle-kernel threshold STE."""
    return cast(Tensor, _JumpReLUFunction.apply(x, threshold, bandwidth))  # type: ignore[no-untyped-call, unused-ignore]


@dataclass(frozen=True)
class JumpReLUSAEConfig:
    """JumpReLU SAE architecture configuration."""

    input_dim: int
    expansion_factor: int = 16
    decoder_unit_norm: bool = True
    initial_threshold: float = 1e-3
    bandwidth: float = 1e-3
    initial_l0: int | None = None

    def __post_init__(self) -> None:
        if self.initial_threshold <= 0:
            raise ValueError("initial_threshold must be positive")
        if self.bandwidth <= 0:
            raise ValueError("bandwidth must be positive")
        if self.initial_l0 is not None and not 0 < self.initial_l0 < self.n_features:
            raise ValueError("initial_l0 must be in [1, n_features)")

    @property
    def n_features(self) -> int:
        return self.input_dim * self.expansion_factor

    def as_dict(self) -> dict[str, int | bool | float | str]:
        return {"sae_type": "jumprelu", **asdict(self)}


class JumpReLUSAE(nn.Module):
    """JumpReLU SAE with positive learned per-feature thresholds."""

    def __init__(self, config: JumpReLUSAEConfig) -> None:
        super().__init__()
        if config.input_dim <= 0:
            raise ValueError("input_dim must be positive")
        if config.expansion_factor <= 0:
            raise ValueError("expansion_factor must be positive")
        self.config = config
        self.encoder = nn.Linear(config.input_dim, config.n_features)
        self.decoder = nn.Linear(config.n_features, config.input_dim)
        self.log_threshold = nn.Parameter(
            torch.full((config.n_features,), float(torch.tensor(config.initial_threshold).log().item()))
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.encoder.weight, a=5**0.5)
        nn.init.zeros_(self.encoder.bias)
        nn.init.kaiming_uniform_(self.decoder.weight, a=5**0.5)
        nn.init.zeros_(self.decoder.bias)
        with torch.no_grad():
            self.log_threshold.fill_(float(torch.tensor(self.config.initial_threshold).log().item()))
        self.normalize_decoder_columns()

    @property
    def threshold(self) -> Tensor:
        return self.log_threshold.exp()

    def forward(self, x: Tensor, *, dead_feature_mask: Tensor | None = None) -> SAEOutput:
        del dead_feature_mask
        centered = x - self.activation_bias
        preacts = functional.relu(self.encoder(centered))
        threshold = self.threshold
        acts = jump_relu(preacts, threshold, bandwidth=self.config.bandwidth)
        x_hat = self.decoder(acts)
        l0 = heaviside_step(preacts, threshold, bandwidth=self.config.bandwidth)
        return SAEOutput(
            x_hat=x_hat,
            preacts=preacts,
            acts=acts,
            active_feature_indices=torch.empty(0, dtype=torch.long, device=acts.device),
            auxk_loss=preacts.new_zeros(()),
            sparsity_loss=l0.float().sum(dim=-1).mean(),
        )

    @torch.no_grad()
    def initialize_threshold_for_l0(self, x: Tensor, *, target_l0: int, max_tokens: int = 4096) -> float:
        """Initialize one shared threshold for a global target assignment count."""
        if x.ndim != 2 or x.shape[1] != self.config.input_dim:
            raise ValueError("threshold calibration expects [tokens, input_dim]")
        if not 0 < target_l0 < self.config.n_features:
            raise ValueError("target_l0 must be in [1, n_features)")
        if max_tokens <= 0:
            raise ValueError("max_tokens must be positive")
        sample = x[:max_tokens]
        preacts = functional.relu(self.encoder(sample - self.activation_bias))
        candidate_k = min(max(target_l0 * 4, target_l0 + 64), self.config.n_features)
        candidates = torch.topk(preacts, k=candidate_k, dim=-1).values.flatten()
        assignment_count = min(target_l0 * sample.shape[0], candidates.numel())
        threshold_rank = candidates.numel() - assignment_count + 1
        threshold = torch.kthvalue(candidates, threshold_rank).values.clamp_min(1e-8)
        self.log_threshold.fill_(threshold.log())
        return float(threshold.detach().cpu().item())

    @torch.no_grad()
    def initialize_threshold(self, threshold: float) -> None:
        """Set every learned threshold to one positive calibrated value."""
        if threshold <= 0:
            raise ValueError("threshold must be positive")
        self.log_threshold.fill_(float(torch.tensor(threshold).log().item()))

    @torch.no_grad()
    def normalize_decoder_columns(self) -> None:
        norms = self.decoder.weight.norm(dim=0, keepdim=True).clamp_min(1e-8)
        self.decoder.weight.div_(norms)

    @property
    def activation_bias(self) -> Tensor:
        if self.decoder.bias is None:
            raise RuntimeError("JumpReLUSAE decoder bias is disabled")
        return self.decoder.bias

    @torch.no_grad()
    def initialize_activation_bias(self, center: Tensor) -> None:
        if center.shape != self.activation_bias.shape:
            raise ValueError("activation center shape does not match SAE input dimension")
        self.activation_bias.copy_(center.to(self.activation_bias.device))

    @torch.no_grad()
    def decoder_directions(self) -> Tensor:
        return self.decoder.weight.transpose(0, 1).detach().clone()
