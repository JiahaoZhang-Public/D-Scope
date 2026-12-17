"""Portable manifest schema for experiment artifacts.

An :class:`ArtifactManifest` records the scientific identity of one retained
artifact (type, experiment, unit, source revisions, input references,
metadata) and derives its content-addressed ID (:func:`dscope.hub.ids.make_artifact_id`)
from that identity, so a tampered or inconsistent manifest fails to load.
``ARTIFACT_SCHEMA_VERSION`` is part of the stored format and is kept
verbatim so that manifests written by the implementation behind the paper
still load. Ported unchanged from the legacy experiment contracts; the JSON
Schema that described the same layout for external validators is not needed
at runtime and is not included (the layout is locked by the golden fixtures).
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from dscope.hub.ids import (
    make_artifact_id,
    validate_artifact_id,
    validate_experiment_id,
    validate_unit_id,
)

__all__ = ["ARTIFACT_SCHEMA_VERSION", "ArtifactManifest", "ArtifactReference"]

ARTIFACT_SCHEMA_VERSION = "sae-diffusion-artifact.v1"


def _json_copy(value: Any) -> Any:
    try:
        return json.loads(json.dumps(value, allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise ValueError("artifact fields must contain finite JSON data") from exc


@dataclass(frozen=True)
class ArtifactReference:
    """Reference to an immutable input artifact."""

    artifact_id: str
    artifact_type: str
    uri: str | None = None
    checksum: str | None = None

    def __post_init__(self) -> None:
        validate_artifact_id(self.artifact_id, expected_type=self.artifact_type)
        if self.uri is None and self.checksum is None:
            raise ValueError("artifact reference requires at least one of uri or checksum")

    def to_dict(self) -> dict[str, Any]:
        """Serialize this reference to JSON-compatible data."""
        result: dict[str, Any] = {
            "artifact_id": self.artifact_id,
            "artifact_type": self.artifact_type,
        }
        if self.uri is not None:
            result["uri"] = self.uri
        if self.checksum is not None:
            result["checksum"] = self.checksum
        return result

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> ArtifactReference:
        """Load a reference from a manifest mapping."""
        return cls(
            artifact_id=str(value["artifact_id"]),
            artifact_type=str(value["artifact_type"]),
            uri=None if value.get("uri") is None else str(value["uri"]),
            checksum=None if value.get("checksum") is None else str(value["checksum"]),
        )


@dataclass(frozen=True)
class ArtifactManifest:
    """Scientific identity and provenance shared by every retained artifact."""

    artifact_id: str
    artifact_type: str
    experiment_id: str
    unit_id: str
    source_revisions: Mapping[str, str]
    inputs: tuple[ArtifactReference, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)
    created_at: str | None = None
    schema_version: str = ARTIFACT_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != ARTIFACT_SCHEMA_VERSION:
            raise ValueError(f"unsupported artifact schema version: {self.schema_version!r}")
        validate_experiment_id(self.experiment_id)
        unit = validate_unit_id(self.unit_id)
        if unit.experiment_id != self.experiment_id:
            raise ValueError("unit_id experiment family does not match experiment_id")
        validate_artifact_id(self.artifact_id, expected_type=self.artifact_type)
        if not self.source_revisions:
            raise ValueError("source_revisions must not be empty")
        for name, revision in self.source_revisions.items():
            if not name or not revision:
                raise ValueError("source revision names and values must be non-empty")
        _json_copy(dict(self.metadata))
        expected = make_artifact_id(self.artifact_type, self.identity_dict())
        if self.artifact_id != expected:
            raise ValueError(f"artifact id mismatch: expected {expected}, got {self.artifact_id}")

    @classmethod
    def create(
        cls,
        *,
        artifact_type: str,
        experiment_id: str,
        unit_id: str,
        source_revisions: Mapping[str, str],
        inputs: Sequence[ArtifactReference] = (),
        metadata: Mapping[str, Any] | None = None,
        created_at: str | None = None,
    ) -> ArtifactManifest:
        """Create a validated manifest and derive its deterministic artifact ID."""
        identity = cls._identity_fields(
            experiment_id=experiment_id,
            unit_id=unit_id,
            source_revisions=source_revisions,
            inputs=inputs,
            metadata=metadata or {},
        )
        return cls(
            artifact_id=make_artifact_id(artifact_type, identity),
            artifact_type=artifact_type,
            experiment_id=experiment_id,
            unit_id=unit_id,
            source_revisions=dict(source_revisions),
            inputs=tuple(inputs),
            metadata=_json_copy(dict(metadata or {})),
            created_at=created_at,
        )

    @staticmethod
    def _identity_fields(
        *,
        experiment_id: str,
        unit_id: str,
        source_revisions: Mapping[str, str],
        inputs: Sequence[ArtifactReference],
        metadata: Mapping[str, Any],
    ) -> dict[str, Any]:
        return {
            "experiment_id": experiment_id,
            "unit_id": str(validate_unit_id(unit_id).canonical()),
            "source_revisions": dict(sorted(source_revisions.items())),
            "inputs": [reference.to_dict() for reference in inputs],
            "metadata": _json_copy(dict(metadata)),
        }

    def identity_dict(self) -> dict[str, Any]:
        """Return fields that determine the artifact ID."""
        return self._identity_fields(
            experiment_id=self.experiment_id,
            unit_id=self.unit_id,
            source_revisions=self.source_revisions,
            inputs=self.inputs,
            metadata=self.metadata,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize this manifest to JSON-compatible data."""
        result = {
            "schema_version": self.schema_version,
            "artifact_id": self.artifact_id,
            "artifact_type": self.artifact_type,
            **self.identity_dict(),
        }
        if self.created_at is not None:
            result["created_at"] = self.created_at
        return result

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> ArtifactManifest:
        """Load and validate a manifest mapping."""
        raw_inputs = value.get("inputs", [])
        if not isinstance(raw_inputs, list):
            raise TypeError("artifact inputs must be a list")
        raw_revisions = value.get("source_revisions")
        if not isinstance(raw_revisions, dict):
            raise TypeError("source_revisions must be a mapping")
        raw_metadata = value.get("metadata", {})
        if not isinstance(raw_metadata, dict):
            raise TypeError("metadata must be a mapping")
        return cls(
            schema_version=str(value.get("schema_version", "")),
            artifact_id=str(value["artifact_id"]),
            artifact_type=str(value["artifact_type"]),
            experiment_id=str(value["experiment_id"]),
            unit_id=str(value["unit_id"]),
            source_revisions={str(key): str(revision) for key, revision in raw_revisions.items()},
            inputs=tuple(ArtifactReference.from_dict(item) for item in raw_inputs),
            metadata=_json_copy(raw_metadata),
            created_at=None if value.get("created_at") is None else str(value["created_at"]),
        )
