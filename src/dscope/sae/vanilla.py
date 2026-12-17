"""Vanilla ReLU-L1 sparse autoencoder."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as functional
from torch import Tensor, nn

from dscope.sae.base import SAEOutput


@dataclass(frozen=True)
class VanillaL1SAEConfig:
    """Vanilla ReLU-L1 SAE architecture configuration."""

    input_dim: int
    expansion_factor: int = 16
    decoder_unit_norm: bool = True

    @property
    def n_features(self) -> int:
        return self.input_dim * self.expansion_factor

    def as_dict(self) -> dict[str, int | bool | str]:
        return {"sae_type": "vanilla_l1", **asdict(self)}


class VanillaL1SAE(nn.Module):
    """Standard ReLU SAE trained with an L1 activation penalty."""

    def __init__(self, config: VanillaL1SAEConfig) -> None:
        super().__init__()
        if config.input_dim <= 0:
            raise ValueError("input_dim must be positive")
        if config.expansion_factor <= 0:
            raise ValueError("expansion_factor must be positive")
        self.config = config
        self.encoder = nn.Linear(config.input_dim, config.n_features)
        self.decoder = nn.Linear(config.n_features, config.input_dim)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.encoder.weight, a=5**0.5)
        nn.init.zeros_(self.encoder.bias)
        nn.init.kaiming_uniform_(self.decoder.weight, a=5**0.5)
        nn.init.zeros_(self.decoder.bias)
        self.normalize_decoder_columns()

    def forward(self, x: Tensor, *, dead_feature_mask: Tensor | None = None) -> SAEOutput:
        del dead_feature_mask
        centered = x - self.activation_bias
        preacts = self.encoder(centered)
        acts = functional.relu(preacts)
        x_hat = self.decoder(acts)
        return SAEOutput(
            x_hat=x_hat,
            preacts=preacts,
            acts=acts,
            active_feature_indices=torch.empty(0, dtype=torch.long, device=acts.device),
            auxk_loss=preacts.new_zeros(()),
            sparsity_loss=acts.float().abs().sum(dim=-1).mean(),
        )

    @torch.no_grad()
    def normalize_decoder_columns(self) -> None:
        norms = self.decoder.weight.norm(dim=0, keepdim=True).clamp_min(1e-8)
        self.decoder.weight.div_(norms)

    @property
    def activation_bias(self) -> Tensor:
        if self.decoder.bias is None:
            raise RuntimeError("VanillaL1SAE decoder bias is disabled")
        return self.decoder.bias

    @torch.no_grad()
    def initialize_activation_bias(self, center: Tensor) -> None:
        if center.shape != self.activation_bias.shape:
            raise ValueError("activation center shape does not match SAE input dimension")
        self.activation_bias.copy_(center.to(self.activation_bias.device))

    @torch.no_grad()
    def decoder_directions(self) -> Tensor:
        return self.decoder.weight.transpose(0, 1).detach().clone()
