"""SAE training: trainer, activation producer, multi-SAE training, sparsity search, unit matrix.

Training layer, alongside ``evaluate`` (the two may import each other). May
import the foundation layer (``models``, ``hooks``, ``data``, ``sae``),
``dscope.config``, ``dscope.runtime`` and ``dscope.hub``.

``single`` and ``multi`` hold the logic behind ``dscope train run`` and
``dscope train multi``; ``config`` resolves shared-activation multi-SAE plans.
``units`` defines the paper's 150-unit matrix and expands its protocol into
``dscope train multi`` jobs (``dscope train expand-units``);
``sparsity_search`` holds the matched-sparsity search that chose the L1 and
JumpReLU sparsity settings (``dscope train sparsity-search``).
"""

from __future__ import annotations

from dscope.train.config import (
    ActivationHookMode,
    ActivationPipelineConfig,
    ActivationRequest,
    MultiSAELoggingConfig,
    MultiSAEPlan,
    NormalizationScope,
    SAEUnitSpec,
    SharedValidationConfig,
    UnitSchedule,
    resolve_multi_sae_plan,
)

__all__ = [
    "ActivationHookMode",
    "ActivationPipelineConfig",
    "ActivationRequest",
    "MultiSAELoggingConfig",
    "MultiSAEPlan",
    "NormalizationScope",
    "SAEUnitSpec",
    "SharedValidationConfig",
    "UnitSchedule",
    "resolve_multi_sae_plan",
]
