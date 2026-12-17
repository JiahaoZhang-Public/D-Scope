"""YAML config loading and CLI override helpers.

Bottom layer: must not import any other ``dscope`` module.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML config file."""
    with Path(path).open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle) or {}
    if not isinstance(loaded, dict):
        raise ValueError(f"config must be a mapping: {path}")
    return loaded


def save_config(config: dict[str, Any], path: str | Path) -> None:
    """Write a YAML config file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, sort_keys=False)


def apply_overrides(config: dict[str, Any], overrides: list[str]) -> dict[str, Any]:
    """Apply dotted-key CLI overrides.

    Overrides accept either `--train.lr 1e-4` or `--train.lr=1e-4`.
    """
    merged = copy.deepcopy(config)
    index = 0
    while index < len(overrides):
        raw_key = overrides[index]
        if not raw_key.startswith("--"):
            raise ValueError(f"override key must start with '--': {raw_key}")
        key_value = raw_key[2:]
        if "=" in key_value:
            key, value = key_value.split("=", 1)
            index += 1
        else:
            if index + 1 >= len(overrides):
                raise ValueError(f"missing value for override {raw_key}")
            key = key_value
            value = overrides[index + 1]
            index += 2
        set_dotted(merged, key, parse_value(value))
    return merged


def set_dotted(config: dict[str, Any], dotted_key: str, value: Any) -> None:
    """Set a nested config value using a dotted key."""
    parts = dotted_key.split(".")
    if not parts or any(not part for part in parts):
        raise ValueError(f"invalid override key: {dotted_key}")
    current = config
    for part in parts[:-1]:
        nested = current.setdefault(part, {})
        if not isinstance(nested, dict):
            raise ValueError(f"cannot set nested override through non-mapping key: {part}")
        current = nested
    current[parts[-1]] = value


def parse_value(value: str) -> Any:
    """Parse scalar override values with YAML semantics."""
    parsed = yaml.safe_load(value)
    if isinstance(parsed, str) and any(marker in value for marker in (".", "e", "E")):
        try:
            return float(value)
        except ValueError:
            return parsed
    return parsed
