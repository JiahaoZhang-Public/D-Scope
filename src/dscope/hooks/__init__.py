"""Activation hook points: locations, module resolver, capture and patching.

Foundation layer, alongside ``models``, ``data`` and ``sae``. May import those
siblings, ``dscope.config``, ``dscope.runtime`` and ``dscope.hub``.
"""

from __future__ import annotations

from dscope.hooks.capture import (
    ActivationCapture,
    CapturedActivation,
    normalize_activation,
)
from dscope.hooks.resolver import resolve_module_path
from dscope.hooks.specs import HookSpec, load_hook_specs
from dscope.hooks.visual import transformer_block_hook_spec

__all__ = [
    "ActivationCapture",
    "CapturedActivation",
    "HookSpec",
    "load_hook_specs",
    "normalize_activation",
    "resolve_module_path",
    "transformer_block_hook_spec",
]
