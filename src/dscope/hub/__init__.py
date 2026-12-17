"""Artifact identity: Hugging Face Hub references, unit and artifact IDs, artifact manifests, digests, export.

- ``ids``: experiment-unit IDs (``<experiment>::<key>=<value>::...``) and
  content-addressed artifact IDs (``<type>:<20 hex digits>``).
- ``manifest``: the portable artifact manifest (``sae-diffusion-artifact.v1``)
  and its input references.
- ``digest``: SHA-256 digests that bind checkpoints, caches and indexes to their inputs.
- ``export``: inference-only checkpoint export (metadata whitelist, optional fp16).
- ``hf://`` references, ``hf://[model/|dataset/]<owner>/<repo>[@<revision>]/<path>``:
  parsed and downloaded by ``dscope.sae.checkpoint`` (the checkpoint loader
  resolves them) and re-exported here as ``HFCheckpointRef``,
  ``is_hf_checkpoint_uri``, ``parse_hf_checkpoint_uri`` and
  ``resolve_checkpoint_path``.

Outside the layer stack so every layer above ``config``/``runtime`` can use it.
It may import only ``dscope.sae`` and ``dscope.config``.
"""

from __future__ import annotations

from dscope.hub.digest import ids_sha256, sha256_file
from dscope.hub.export import SAFE_METADATA_KEYS, export_checkpoint, sanitize_checkpoint
from dscope.hub.ids import (
    ExperimentUnitId,
    make_artifact_id,
    validate_artifact_id,
    validate_experiment_id,
    validate_unit_id,
)
from dscope.hub.manifest import ARTIFACT_SCHEMA_VERSION, ArtifactManifest, ArtifactReference
from dscope.sae.checkpoint import (
    HFCheckpointRef,
    is_hf_checkpoint_uri,
    parse_hf_checkpoint_uri,
    resolve_checkpoint_path,
)

__all__ = [
    "ARTIFACT_SCHEMA_VERSION",
    "SAFE_METADATA_KEYS",
    "ArtifactManifest",
    "ArtifactReference",
    "ExperimentUnitId",
    "HFCheckpointRef",
    "export_checkpoint",
    "ids_sha256",
    "is_hf_checkpoint_uri",
    "make_artifact_id",
    "parse_hf_checkpoint_uri",
    "resolve_checkpoint_path",
    "sanitize_checkpoint",
    "sha256_file",
    "validate_artifact_id",
    "validate_experiment_id",
    "validate_unit_id",
]
