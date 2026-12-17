"""TopK sparse autoencoder."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as functional
from torch import Tensor, nn

from dscope.sae.auxk import compute_auxk_loss
from dscope.sae.base import SAEOutput as SAEOutput


@dataclass(frozen=True)
class TopKSAEConfig:
    """TopK SAE architecture configuration."""

    input_dim: int
    expansion_factor: int = 16
    top_k: int = 64
    decoder_unit_norm: bool = True

    @property
    def n_features(self) -> int:
        """Number of sparse dictionary features."""
        return self.input_dim * self.expansion_factor

    def as_dict(self) -> dict[str, int | bool | str]:
        """Return a serializable config mapping."""
        return {"sae_type": "topk", **asdict(self)}


class TopKSAE(nn.Module):
    """TopK SAE with a shared activation-space center and decoder bias."""

    def __init__(self, config: TopKSAEConfig) -> None:
        super().__init__()
        if config.input_dim <= 0:
            raise ValueError("input_dim must be positive")
        if config.expansion_factor <= 0:
            raise ValueError("expansion_factor must be positive")
        if not 0 < config.top_k <= config.n_features:
            raise ValueError("top_k must be in [1, n_features]")
        self.config = config
        self.encoder = nn.Linear(config.input_dim, config.n_features)
        self.decoder = nn.Linear(config.n_features, config.input_dim)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Initialize encoder/decoder weights."""
        nn.init.kaiming_uniform_(self.encoder.weight, a=5**0.5)
        nn.init.zeros_(self.encoder.bias)
        nn.init.kaiming_uniform_(self.decoder.weight, a=5**0.5)
        nn.init.zeros_(self.decoder.bias)
        self.normalize_decoder_columns()

    def forward(self, x: Tensor, *, dead_feature_mask: Tensor | None = None) -> SAEOutput:
        """Encode centered activations with ReLU TopK and decode in input space."""
        centered = x - self.activation_bias
        preacts = self.encoder(centered)
        positive = functional.relu(preacts)
        top_values, top_indices = torch.topk(positive, k=self.config.top_k, dim=-1)
        acts = torch.zeros_like(positive)
        acts.scatter_(dim=-1, index=top_indices, src=top_values)
        x_hat = self.decoder(acts)
        residual = x.detach() - x_hat.detach()
        auxk_loss = compute_auxk_loss(
            preacts=preacts,
            residual=residual,
            decoder_weight=self.decoder.weight,
            dead_feature_mask=dead_feature_mask,
            auxk_k=self.config.top_k,
        )
        return SAEOutput(
            x_hat=x_hat,
            preacts=preacts,
            acts=acts,
            active_feature_indices=top_indices,
            auxk_loss=auxk_loss,
            sparsity_loss=preacts.new_zeros(()),
        )

    @torch.no_grad()
    def normalize_decoder_columns(self) -> None:
        """Normalize decoder columns to unit L2 norm."""
        norms = self.decoder.weight.norm(dim=0, keepdim=True).clamp_min(1e-8)
        self.decoder.weight.div_(norms)

    @property
    def activation_bias(self) -> Tensor:
        """Shared activation-space center used before encoder and after decoder."""
        if self.decoder.bias is None:
            raise RuntimeError("TopKSAE decoder bias is disabled")
        return self.decoder.bias

    @torch.no_grad()
    def initialize_activation_bias(self, center: Tensor) -> None:
        """Initialize the activation-space center from calibration activations."""
        if center.shape != self.activation_bias.shape:
            raise ValueError(
                "activation center shape does not match SAE input dimension: "
                f"{tuple(center.shape)} != {tuple(self.activation_bias.shape)}"
            )
        self.activation_bias.copy_(center.to(self.activation_bias.device))

    @torch.no_grad()
    def decoder_directions(self) -> Tensor:
        """Return decoder dictionary directions shaped `[n_features, input_dim]`."""
        return self.decoder.weight.transpose(0, 1).detach().clone()
