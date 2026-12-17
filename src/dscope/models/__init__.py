"""Diffusion-transformer adapters: SANA-Sprint (student and teacher) and Nitro-1-PixArt.

Foundation layer, alongside ``hooks``, ``data`` and ``sae``. May import those
siblings, ``dscope.config``, ``dscope.runtime`` and ``dscope.hub``.
"""

from __future__ import annotations

from typing import cast

from dscope.models.base import AdapterBatch, ModelAdapter, VisualModelAdapter
from dscope.models.pixart import NitroPixArtAdapter, PixArtSigmaAdapter
from dscope.models.registry import AdapterRegistry, get_adapter, register_adapter
from dscope.models.sana import SanaSprintAdapter, SanaTeacherAdapter

__all__ = [
    "AdapterBatch",
    "AdapterRegistry",
    "ModelAdapter",
    "NitroPixArtAdapter",
    "PixArtSigmaAdapter",
    "SanaSprintAdapter",
    "SanaTeacherAdapter",
    "VisualModelAdapter",
    "get_adapter",
    "get_visual_adapter",
    "register_adapter",
    "register_builtin_adapters",
]


def register_builtin_adapters() -> None:
    """Register all built-in visual adapter factories."""
    register_adapter("sana_sprint", SanaSprintAdapter, overwrite=True)
    register_adapter("sana_teacher", SanaTeacherAdapter, overwrite=True)
    register_adapter("nitro_pixart", NitroPixArtAdapter, overwrite=True)
    register_adapter("pixart_sigma", PixArtSigmaAdapter, overwrite=True)


def get_visual_adapter(name: str) -> VisualModelAdapter:
    """Return a registered adapter that implements the visual DiT contract."""
    adapter = get_adapter(name)
    required = (
        "visual_transformer",
        "capture_visual_activations",
        "generate_images",
        "generate_images_and_capture_visual_activations",
    )
    missing = [attribute for attribute in required if not callable(getattr(adapter, attribute, None))]
    if missing:
        raise TypeError(f"adapter {name!r} is not visual; missing: {', '.join(missing)}")
    return cast(VisualModelAdapter, adapter)


register_builtin_adapters()
