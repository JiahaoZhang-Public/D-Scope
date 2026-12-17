"""Hook specification objects."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import yaml

HookIO = Literal["input", "output", "output_minus_input"]


@dataclass(frozen=True)
class HookSpec:
    """Declarative activation hook target."""

    name: str
    module_path: str
    activation_type: str
    io: HookIO
    index: int | None = None
    input_index: int | None = None
    output_index: int | None = None

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("hook name cannot be empty")
        if not self.module_path:
            raise ValueError("module_path cannot be empty")
        if self.io not in ("input", "output", "output_minus_input"):
            raise ValueError(f"invalid hook io: {self.io}")


def hook_spec_from_mapping(mapping: dict[str, Any]) -> HookSpec:
    """Create a hook spec from a YAML mapping."""
    return HookSpec(
        name=str(mapping["name"]),
        module_path=str(mapping["module_path"]),
        activation_type=str(mapping["activation_type"]),
        io=mapping["io"],
        index=mapping.get("index"),
        input_index=mapping.get("input_index"),
        output_index=mapping.get("output_index"),
    )


def _format_hook_template(template: dict[str, Any], *, layer: int) -> dict[str, Any]:
    formatted: dict[str, Any] = {}
    for key, value in template.items():
        if isinstance(value, str):
            formatted[key] = value.format(layer=layer)
        else:
            formatted[key] = value
    return formatted


def load_hook_specs(path: str | Path, *, layer: int | None = None) -> list[HookSpec]:
    """Load hook specs from a YAML file."""
    with Path(path).open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle) or {}
    template = loaded.get("hook_template")
    if layer is not None and template is not None:
        if not isinstance(template, dict):
            raise ValueError(f"hook_template must be a mapping: {path}")
        return [hook_spec_from_mapping(_format_hook_template(template, layer=layer))]
    hooks = loaded.get("hooks", [])
    if not isinstance(hooks, list):
        raise ValueError(f"hooks must be a list: {path}")
    return [hook_spec_from_mapping(hook) for hook in hooks]
