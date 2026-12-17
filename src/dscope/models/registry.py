"""Registry for model adapter factories."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from dscope.models.base import ModelAdapter

AdapterFactory = Callable[..., ModelAdapter]


class AdapterRegistry:
    """Mutable registry mapping adapter names to factories."""

    def __init__(self) -> None:
        self._factories: dict[str, AdapterFactory] = {}

    def register(self, name: str, factory: AdapterFactory, *, overwrite: bool = False) -> None:
        """Register an adapter factory."""
        normalized = normalize_adapter_name(name)
        if normalized in self._factories and not overwrite:
            raise KeyError(f"adapter already registered: {normalized}")
        self._factories[normalized] = factory

    def create(self, name: str, **kwargs: Any) -> ModelAdapter:
        """Instantiate a registered adapter."""
        normalized = normalize_adapter_name(name)
        try:
            factory = self._factories[normalized]
        except KeyError as exc:
            available = ", ".join(sorted(self._factories)) or "<none>"
            raise KeyError(f"unknown adapter {normalized!r}; available: {available}") from exc
        return factory(**kwargs)

    def names(self) -> list[str]:
        """Return registered adapter names."""
        return sorted(self._factories)


def normalize_adapter_name(name: str) -> str:
    """Normalize adapter names used in configs."""
    normalized = name.strip().lower().replace("-", "_")
    if not normalized:
        raise ValueError("adapter name cannot be empty")
    return normalized


_REGISTRY = AdapterRegistry()


def register_adapter(name: str, factory: AdapterFactory, *, overwrite: bool = False) -> None:
    """Register a global adapter factory."""
    _REGISTRY.register(name, factory, overwrite=overwrite)


def get_adapter(name: str, **kwargs: Any) -> ModelAdapter:
    """Instantiate an adapter from the global registry."""
    return _REGISTRY.create(name, **kwargs)


def registered_adapters() -> list[str]:
    """Return globally registered adapter names."""
    return _REGISTRY.names()
