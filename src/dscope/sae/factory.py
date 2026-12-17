"""Factory helpers for supported sparse-autoencoder families."""

from __future__ import annotations

from typing import Any, TypeAlias

from dscope.sae.base import SAEType
from dscope.sae.jumprelu import JumpReLUSAE, JumpReLUSAEConfig
from dscope.sae.topk import TopKSAE, TopKSAEConfig
from dscope.sae.vanilla import VanillaL1SAE, VanillaL1SAEConfig

SAEModel: TypeAlias = TopKSAE | VanillaL1SAE | JumpReLUSAE
SAEConfig: TypeAlias = TopKSAEConfig | VanillaL1SAEConfig | JumpReLUSAEConfig


def build_sae(
    *,
    sae_type: SAEType,
    input_dim: int,
    expansion_factor: int,
    decoder_unit_norm: bool,
    top_k: int = 64,
    jumprelu_initial_threshold: float = 1e-3,
    jumprelu_bandwidth: float = 1e-3,
    jumprelu_initial_l0: int | None = None,
) -> SAEModel:
    """Construct one supported SAE family."""
    if sae_type == "topk":
        return TopKSAE(
            TopKSAEConfig(
                input_dim=input_dim,
                expansion_factor=expansion_factor,
                top_k=top_k,
                decoder_unit_norm=decoder_unit_norm,
            )
        )
    if sae_type == "vanilla_l1":
        return VanillaL1SAE(
            VanillaL1SAEConfig(
                input_dim=input_dim,
                expansion_factor=expansion_factor,
                decoder_unit_norm=decoder_unit_norm,
            )
        )
    if sae_type == "jumprelu":
        return JumpReLUSAE(
            JumpReLUSAEConfig(
                input_dim=input_dim,
                expansion_factor=expansion_factor,
                decoder_unit_norm=decoder_unit_norm,
                initial_threshold=jumprelu_initial_threshold,
                bandwidth=jumprelu_bandwidth,
                initial_l0=jumprelu_initial_l0,
            )
        )
    raise ValueError(f"unsupported SAE type: {sae_type}")


def load_sae_config(mapping: dict[str, Any]) -> SAEConfig:
    """Load a typed SAE config, treating legacy checkpoints as TopK."""
    values = dict(mapping)
    sae_type = values.pop("sae_type", "topk")
    if sae_type == "topk":
        return TopKSAEConfig(**values)
    if sae_type == "vanilla_l1":
        return VanillaL1SAEConfig(**values)
    if sae_type == "jumprelu":
        return JumpReLUSAEConfig(**values)
    raise ValueError(f"unsupported checkpoint SAE type: {sae_type}")


def build_sae_from_config(config: SAEConfig) -> SAEModel:
    """Construct an SAE from a typed checkpoint config."""
    if isinstance(config, TopKSAEConfig):
        return TopKSAE(config)
    if isinstance(config, VanillaL1SAEConfig):
        return VanillaL1SAE(config)
    if isinstance(config, JumpReLUSAEConfig):
        return JumpReLUSAE(config)
    raise TypeError(f"unsupported SAE config: {type(config).__name__}")


def sae_type_of(sae: SAEModel) -> SAEType:
    """Return the stable family identifier for an SAE instance."""
    if isinstance(sae, TopKSAE):
        return "topk"
    if isinstance(sae, VanillaL1SAE):
        return "vanilla_l1"
    if isinstance(sae, JumpReLUSAE):
        return "jumprelu"
    raise TypeError(f"unsupported SAE model: {type(sae).__name__}")
