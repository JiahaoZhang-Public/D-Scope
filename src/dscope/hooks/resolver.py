"""Module path resolver for hook specs."""

from __future__ import annotations

from torch import nn


def resolve_module_path(root: nn.Module, module_path: str) -> nn.Module:
    """Resolve dotted module paths, including numeric ModuleList indices."""
    current: nn.Module | object = root
    for part in module_path.split("."):
        if not part:
            raise ValueError(f"invalid empty path component in {module_path!r}")
        if part.isdigit():
            try:
                current = current[int(part)]  # type: ignore[index]
            except (IndexError, TypeError) as exc:
                raise AttributeError(f"cannot index {type(current).__name__} with {part}") from exc
            continue
        if not hasattr(current, part):
            raise AttributeError(f"{type(current).__name__} has no child/module {part!r}")
        current = getattr(current, part)
    if not isinstance(current, nn.Module):
        raise TypeError(f"resolved object is not an nn.Module: {module_path}")
    return current
