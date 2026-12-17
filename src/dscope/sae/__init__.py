"""Sparse autoencoders: TopK, JumpReLU and vanilla L1 families, AuxK, activation normalizers, factory, checkpoints.

Foundation layer, alongside ``models``, ``hooks`` and ``data``. May import those
siblings, ``dscope.config``, ``dscope.runtime`` and ``dscope.hub``.
"""

from __future__ import annotations

from dscope.sae.base import SAEOutput, SAEType
from dscope.sae.checkpoint import CheckpointBundle, load_checkpoint, save_checkpoint
from dscope.sae.factory import SAEConfig, SAEModel, build_sae, build_sae_from_config
from dscope.sae.jumprelu import JumpReLUSAE, JumpReLUSAEConfig
from dscope.sae.normalize import ActivationNormalizer, NormalizerConfig
from dscope.sae.topk import TopKSAE, TopKSAEConfig
from dscope.sae.vanilla import VanillaL1SAE, VanillaL1SAEConfig

__all__ = [
    "ActivationNormalizer",
    "CheckpointBundle",
    "NormalizerConfig",
    "SAEConfig",
    "SAEModel",
    "SAEOutput",
    "SAEType",
    "JumpReLUSAE",
    "JumpReLUSAEConfig",
    "TopKSAE",
    "TopKSAEConfig",
    "VanillaL1SAE",
    "VanillaL1SAEConfig",
    "build_sae",
    "build_sae_from_config",
    "load_checkpoint",
    "save_checkpoint",
]
