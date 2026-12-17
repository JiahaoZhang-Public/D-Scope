"""Golden equivalence of ``dscope.hub`` and the ``hf://`` checkpoint references (group ``hub/``).

The single case, ``hub/ids_manifests_export``, has two halves:

- ``hf://`` checkpoint references (``dscope.sae.checkpoint``) and the
  inference-checkpoint export (``dscope.hub.export``), checked by
  ``test_hub_case``;
- unit and artifact IDs and the artifact manifest (``dscope.hub.ids``,
  ``dscope.hub.manifest``), checked by ``test_hub_ids_and_manifests``, which
  is skipped until those modules exist.

The export half rebuilds the generator's toy checkpoint (a JumpReLU unit with
the ``rms`` normalizer) from the stored parameters, normalizer state and
metadata, and saves it with the ported trainer. Together the two tests check
every output of the case.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import pytest
import torch
from golden_evidence_support import NORMALIZATIONS
from golden_foundation_support import prefixed, trainer_config_kwargs
from golden_support import GoldenCase, GoldenStore

from dscope.hub.export import SAFE_METADATA_KEYS, export_checkpoint, sanitize_checkpoint
from dscope.sae.checkpoint import is_hf_checkpoint_uri, parse_hf_checkpoint_uri, resolve_checkpoint_path
from dscope.sae.normalize import ActivationNormalizer
from dscope.train.trainer import SAETrainer, SAETrainerConfig

CASE_ID = "hub/ids_manifests_export"
TABLES = "outputs.json"
# The outputs of the ids/manifest half; every other output belongs to the export half.
IDS_MANIFEST_OUTPUTS = frozenset({"ids", "manifest", "manifest_roundtrip_equal"})

Runner = Callable[[GoldenStore, GoldenCase, Path], None]


def _errors(call: Callable[[], Any]) -> Any:
    try:
        return {"result": call()}
    except (TypeError, ValueError) as exc:
        return {"error": type(exc).__name__, "message": str(exc)}


def _check_half(golden: GoldenStore, case: GoldenCase, actual: Mapping[str, Any], *, other: frozenset[str]) -> None:
    """Compare ``actual``, which must hold exactly the ``outputs.json`` keys outside ``other``."""
    expected = case.outputs(TABLES)
    assert set(expected) - set(actual) == other
    golden.check(case, {**actual, **{key: expected[key] for key in other}}, file=TABLES)


def _norm_id(config: Mapping[str, Any]) -> str:
    matches = [
        norm_id
        for norm_id, (kind, center) in NORMALIZATIONS.items()
        if (kind, center) == (config["type"], config["center"])
    ]
    assert len(matches) == 1, config
    return matches[0]


def _save_toy_checkpoint(case: GoldenCase, path: Path) -> dict[str, Any]:
    """Save the generator's toy training checkpoint from the stored inputs; return the raw checkpoint dict.

    The stored ``sae.*`` parameters are the unit's calibrated state, so the
    calibration itself (covered by the ``sae/`` cases) is not repeated.
    """
    tensors = case.inputs("inputs.safetensors")
    recorded = case.inputs("inputs.json")
    scalars = recorded["normalizer_scalars"]
    family = str(recorded["sae_config"]["sae_type"])
    normalizer = ActivationNormalizer.from_state_dict({**scalars, **prefixed(tensors, "normalizer.")})
    torch.manual_seed(0)
    trainer = SAETrainer(
        SAETrainerConfig(**trainer_config_kwargs(family, _norm_id(scalars["config"]))), normalizer=normalizer
    )
    trainer.sae.load_state_dict(prefixed(tensors, "sae."))
    assert trainer.sae.config.as_dict() == recorded["sae_config"]
    trainer.save(str(path), metadata=dict(recorded["metadata"]), include_optimizer=True)
    return dict(torch.load(path, map_location="cpu", weights_only=False))


def _references_and_export(golden: GoldenStore, case: GoldenCase, tmp: Path) -> None:
    uris = [str(uri) for uri in case.params["uris"]]
    references = {uri: _errors(lambda uri=uri: parse_hf_checkpoint_uri(uri).__dict__) for uri in uris}
    paths = {value: resolve_checkpoint_path(value).as_posix() for value in ("runs/unit", "runs/unit/best.pt")}
    source = tmp / "source.pt"
    raw = _save_toy_checkpoint(case, source)
    sanitized = sanitize_checkpoint(raw)
    export_checkpoint(source, tmp / "fp16.pt", dtype=torch.float16, include_training_state=False)
    export_checkpoint(source, tmp / "full.pt", dtype=None, include_training_state=True)
    fp16 = torch.load(tmp / "fp16.pt", map_location="cpu", weights_only=False)
    full = torch.load(tmp / "full.pt", map_location="cpu", weights_only=False)
    _check_half(
        golden,
        case,
        {
            "hf_references": references,
            "is_hf": {uri: is_hf_checkpoint_uri(uri) for uri in uris},
            "resolve_local": paths,
            "safe_metadata_keys": SAFE_METADATA_KEYS,
            "sanitized": {
                "keys": sorted(sanitized),
                "metadata": sanitized["metadata"],
                "trainer_state": sanitized["trainer_state"],
                "optimizer_state": sanitized["optimizer_state"],
                "format_version": sanitized["format_version"],
            },
            "fp16_dtypes": {key: str(value.dtype) for key, value in fp16["sae_state_dict"].items()},
            "fp16_normalizer_dtypes": {
                key: str(value.dtype) for key, value in fp16["normalizer"].items() if isinstance(value, torch.Tensor)
            },
            "full_keeps": {
                "trainer_state_keys": sorted(full["trainer_state"]),
                "optimizer_state": full["optimizer_state"],
                "metadata_keys": sorted(full["metadata"]),
            },
        },
        other=IDS_MANIFEST_OUTPUTS,
    )
    golden.check(
        case,
        {f"fp16.{key}": value for key, value in fp16["sae_state_dict"].items()},
        file="outputs.safetensors",
    )


RUNNERS: dict[str, Runner] = {CASE_ID: _references_and_export}


def test_every_hub_case_has_a_runner(golden: GoldenStore) -> None:
    assert set(golden.ids("hub/")) == set(RUNNERS)
    assert set(golden.case(CASE_ID).outputs(TABLES)) > IDS_MANIFEST_OUTPUTS


@pytest.mark.parametrize("case_id", GoldenStore(Path(__file__).resolve().parent / "fixtures").ids("hub/"))
def test_hub_case(golden: GoldenStore, case_id: str, tmp_path: Path) -> None:
    RUNNERS[case_id](golden, golden.case(case_id), tmp_path)


def test_hub_ids_and_manifests(golden: GoldenStore) -> None:
    """Unit and artifact IDs and the artifact-manifest round trip (``dscope.hub.ids`` / ``dscope.hub.manifest``)."""
    ids_module = pytest.importorskip("dscope.hub.ids")
    manifest_module = pytest.importorskip("dscope.hub.manifest")
    experiment_unit_id = ids_module.ExperimentUnitId
    make_artifact_id = ids_module.make_artifact_id
    artifact_manifest = manifest_module.ArtifactManifest

    unit = experiment_unit_id.from_components(
        "E102", {"seed": 0, "layer": 14, "model": "sana-sprint", "zeta": "x", "sae": "topk"}
    )
    ids = {
        "from_components": str(unit),
        "canonical_of_parsed": str(experiment_unit_id.parse("E102::sae=topk::model=sana-sprint::layer=14").canonical()),
        "as_dict": unit.as_dict(),
        "require_missing": _errors(lambda: str(unit.require(["model", "lr"]))),
        "bad_experiment": _errors(lambda: ids_module.validate_experiment_id("E012")),
        "bad_component": _errors(lambda: str(ids_module.validate_unit_id("E102::Model=x"))),
        "artifact_id": make_artifact_id("sae-checkpoint", {"b": [1, 2], "a": {"z": 1.5, "y": None}}),
        "artifact_id_nan": _errors(lambda: make_artifact_id("x", {"v": float("nan")})),
        "validate_artifact_id": _errors(
            lambda: ids_module.validate_artifact_id(
                "sae-checkpoint:0123456789abcdef0123", expected_type="feature-index"
            )
        ),
    }
    manifest = artifact_manifest.create(
        artifact_type="sae-checkpoint",
        experiment_id="E102",
        unit_id="E102::sae=topk::layer=14::model=sana-sprint",
        source_revisions={"core": "test-core", "experiments": "test-experiments"},
        inputs=[
            manifest_module.ArtifactReference.from_dict(
                {
                    "artifact_id": make_artifact_id("dataset", {"n": 1}),
                    "artifact_type": "dataset",
                    "uri": "hf://datasets/x/y",
                    "checksum": "abc",
                }
            )
        ],
        metadata={"steps": 100000, "normalization": "rms"},
        created_at="2026-09-29T00:00:00Z",
    )
    roundtrip = artifact_manifest.from_dict(manifest.to_dict())
    case = golden.case(CASE_ID)
    other = frozenset(set(case.outputs(TABLES)) - IDS_MANIFEST_OUTPUTS)
    _check_half(
        golden,
        case,
        {
            "ids": ids,
            "manifest": manifest.to_dict(),
            "manifest_roundtrip_equal": roundtrip.to_dict() == manifest.to_dict(),
        },
        other=other,
    )
