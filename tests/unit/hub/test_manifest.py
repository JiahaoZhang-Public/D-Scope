"""Artifact manifests (ported from the legacy contract tests).

``LEGACY_SAE_MANIFEST`` is the legacy golden fixture of those tests; the JSON
Schema validation tests were not ported with the schema (no runtime use).
"""

from __future__ import annotations

import copy

import pytest

import dscope.hub
from dscope.hub.manifest import ARTIFACT_SCHEMA_VERSION, ArtifactManifest, ArtifactReference

LEGACY_SAE_MANIFEST = {
    "schema_version": "sae-diffusion-artifact.v1",
    "artifact_id": "sae:d3f6cae2142ab21131a8",
    "artifact_type": "sae",
    "experiment_id": "E101",
    "unit_id": "E101::model=sana-sprint::layer=14::variant=mean-center-auxk::lr=3e-5::seed=0",
    "source_revisions": {
        "core": "core-revision",
        "experiments": "experiments-revision",
        "execution-wrapper": "wrapper-revision",
    },
    "inputs": [],
    "metadata": {
        "model_revision": "model-revision",
        "hook_name": "block_14_resid_post",
        "num_inference_steps": 1,
        "expansion_factor": 16,
        "top_k": 64,
    },
    "created_at": "2026-01-01T00:00:00Z",
}


def test_sae_artifact_manifest_matches_the_legacy_fixture() -> None:
    manifest = ArtifactManifest.create(
        artifact_type="sae",
        experiment_id="E101",
        unit_id="E101::model=sana-sprint::layer=14::variant=mean-center-auxk::lr=3e-5::seed=0",
        source_revisions={
            "core": "core-revision",
            "experiments": "experiments-revision",
            "execution-wrapper": "wrapper-revision",
        },
        metadata={
            "model_revision": "model-revision",
            "hook_name": "block_14_resid_post",
            "num_inference_steps": 1,
            "expansion_factor": 16,
            "top_k": 64,
        },
        created_at="2026-01-01T00:00:00Z",
    )

    assert ARTIFACT_SCHEMA_VERSION == "sae-diffusion-artifact.v1"
    assert manifest.to_dict() == LEGACY_SAE_MANIFEST
    assert ArtifactManifest.from_dict(LEGACY_SAE_MANIFEST) == manifest


def test_downstream_artifact_identity_includes_inputs() -> None:
    source = ArtifactReference(
        artifact_id="sae:0123456789abcdefabcd",
        artifact_type="sae",
        checksum="sha256:source",
    )
    first = ArtifactManifest.create(
        artifact_type="feature-evidence",
        experiment_id="E201",
        unit_id="E201::sae=sana-sprint-layer14::stage=evidence",
        source_revisions={"experiments": "revision"},
        inputs=[source],
        metadata={"selection_policy": "unique-image-top-patch", "top_units": 64},
    )
    second = ArtifactManifest.create(
        artifact_type="feature-evidence",
        experiment_id="E201",
        unit_id="E201::sae=sana-sprint-layer14::stage=evidence",
        source_revisions={"experiments": "revision"},
        metadata={"selection_policy": "unique-image-top-patch", "top_units": 64},
    )

    assert first.artifact_id != second.artifact_id
    assert ArtifactManifest.from_dict(first.to_dict()) == first


def test_manifest_rejects_tampered_artifact_id() -> None:
    expected = copy.deepcopy(LEGACY_SAE_MANIFEST)
    expected["artifact_id"] = "sae:00000000000000000000"

    with pytest.raises(ValueError, match="artifact id mismatch"):
        ArtifactManifest.from_dict(expected)


def test_manifest_rejects_inconsistent_fields() -> None:
    with pytest.raises(ValueError, match="experiment family"):
        ArtifactManifest.create(
            artifact_type="sae", experiment_id="E101", unit_id="E102::model=x", source_revisions={"code": "r"}
        )
    with pytest.raises(ValueError, match="source_revisions must not be empty"):
        ArtifactManifest.create(artifact_type="sae", experiment_id="E101", unit_id="E101::model=x", source_revisions={})
    with pytest.raises(ValueError, match="uri or checksum"):
        ArtifactReference(artifact_id="sae:0123456789abcdefabcd", artifact_type="sae")
    with pytest.raises(ValueError, match="unsupported artifact schema version"):
        ArtifactManifest.from_dict({**LEGACY_SAE_MANIFEST, "schema_version": "other.v1"})


def test_hub_exports_references_ids_and_manifests() -> None:
    reference = dscope.hub.parse_hf_checkpoint_uri("hf://dataset/owner/repo@abc/units/u/manifest.json")

    assert (reference.repo_id, reference.revision, reference.repo_type, reference.filename) == (
        "owner/repo",
        "abc",
        "dataset",
        "units/u/manifest.json",
    )
    assert dscope.hub.is_hf_checkpoint_uri("hf://owner/repo/x.pt")
    assert dscope.hub.ArtifactManifest is ArtifactManifest
    assert dscope.hub.validate_unit_id("E101::model=x").experiment_id == "E101"
