"""Canonical identifiers for experiment protocols, units, and artifacts.

- Experiment IDs: ``E`` followed by three digits, the first non-zero.
- Experiment-unit IDs: ``<experiment>::<key>=<value>::...``, with components in
  a canonical order (``model``, ``layer``, ``variant``, ``lr``, ``seed``,
  ``sae``, ``stage``, then the rest alphabetically).
- Artifact IDs: ``<type>:<digest>``, the first 20 hex digits of the SHA-256 of
  the artifact's scientific identity as canonical JSON.

These are the formats of the artifact manifests (:mod:`dscope.hub.manifest`);
the unit IDs of the paper's SAE dictionaries
(``<model>__layer_<NN>__<input setting>__<family>``) are built by
``dscope.train.units``. Ported unchanged from the legacy experiment contracts.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = [
    "ExperimentUnitId",
    "make_artifact_id",
    "validate_artifact_id",
    "validate_experiment_id",
    "validate_unit_id",
]

_EXPERIMENT_ID = re.compile(r"^E[1-9][0-9]{2}$")
_COMPONENT_KEY = re.compile(r"^[a-z][a-z0-9_]*$")
_COMPONENT_VALUE = re.compile(r"^[a-z0-9][a-z0-9._+-]*$")
_ARTIFACT_TYPE = re.compile(r"^[a-z][a-z0-9-]*$")
_ARTIFACT_ID = re.compile(r"^(?P<kind>[a-z][a-z0-9-]*):(?P<digest>[0-9a-f]{20})$")
_PREFERRED_COMPONENT_ORDER = ("model", "layer", "variant", "lr", "seed", "sae", "stage")


def validate_experiment_id(value: str) -> str:
    """Validate and return an experiment protocol identifier (``E`` and three digits, the first non-zero)."""
    if not _EXPERIMENT_ID.fullmatch(value):
        raise ValueError(
            f"invalid experiment id {value!r}; expected E followed by three digits, with a non-zero family"
        )
    return value


@dataclass(frozen=True)
class ExperimentUnitId:
    """Human-readable identity for one unit within an experiment protocol."""

    experiment_id: str
    components: tuple[tuple[str, str], ...]

    def __post_init__(self) -> None:
        validate_experiment_id(self.experiment_id)
        seen: set[str] = set()
        for key, value in self.components:
            if not _COMPONENT_KEY.fullmatch(key):
                raise ValueError(f"invalid unit component key: {key!r}")
            if key in seen:
                raise ValueError(f"duplicate unit component key: {key!r}")
            if not _COMPONENT_VALUE.fullmatch(value):
                raise ValueError(f"invalid unit component value for {key}: {value!r}")
            seen.add(key)

    @classmethod
    def parse(cls, value: str) -> ExperimentUnitId:
        """Parse ``<experiment>::model=sana-sprint::layer=14`` into a structured ID."""
        parts = value.split("::")
        if not parts or not parts[0]:
            raise ValueError("unit id is empty")
        components: list[tuple[str, str]] = []
        for part in parts[1:]:
            if "=" not in part:
                raise ValueError(f"invalid unit component {part!r}; expected key=value")
            key, component_value = part.split("=", 1)
            components.append((key, component_value))
        if not components:
            raise ValueError("unit id must contain at least one component")
        return cls(parts[0], tuple(components))

    @classmethod
    def from_components(cls, experiment_id: str, components: Mapping[str, object]) -> ExperimentUnitId:
        """Build a canonical unit ID from component values."""
        preferred = {key: index for index, key in enumerate(_PREFERRED_COMPONENT_ORDER)}
        ordered = sorted(components.items(), key=lambda item: (preferred.get(item[0], len(preferred)), item[0]))
        return cls(experiment_id, tuple((key, str(value)) for key, value in ordered))

    def require(self, keys: Sequence[str]) -> ExperimentUnitId:
        """Require component keys and return this ID for fluent validation."""
        available = {key for key, _ in self.components}
        missing = [key for key in keys if key not in available]
        if missing:
            raise ValueError(f"unit id {self} is missing required components: {', '.join(missing)}")
        return self

    def as_dict(self) -> dict[str, str]:
        """Return components as a new mapping."""
        return dict(self.components)

    def canonical(self) -> ExperimentUnitId:
        """Return the same identity with components in canonical order."""
        return self.from_components(self.experiment_id, self.as_dict())

    def __str__(self) -> str:
        components = "::".join(f"{key}={value}" for key, value in self.components)
        return f"{self.experiment_id}::{components}"


def validate_unit_id(value: str, *, required_components: Sequence[str] = ()) -> ExperimentUnitId:
    """Parse and validate a unit ID, including optional required components."""
    return ExperimentUnitId.parse(value).require(required_components)


def make_artifact_id(artifact_type: str, identity: Mapping[str, Any]) -> str:
    """Create a deterministic content-addressed ID from scientific identity fields."""
    if not _ARTIFACT_TYPE.fullmatch(artifact_type):
        raise ValueError(f"invalid artifact type: {artifact_type!r}")
    try:
        canonical = json.dumps(identity, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("artifact identity must be finite JSON data") from exc
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:20]
    return f"{artifact_type}:{digest}"


def validate_artifact_id(value: str, *, expected_type: str | None = None) -> str:
    """Validate a content-addressed artifact identifier."""
    match = _ARTIFACT_ID.fullmatch(value)
    if match is None:
        raise ValueError(f"invalid artifact id: {value!r}")
    if expected_type is not None and match.group("kind") != expected_type:
        raise ValueError(f"artifact id type {match.group('kind')!r} does not match {expected_type!r}")
    return value
