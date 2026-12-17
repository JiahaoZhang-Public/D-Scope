"""The run-directory contract (``dscope.bench.runs``)."""

from __future__ import annotations

import json
from pathlib import Path

from dscope.bench.runs import (
    NO_INTERVENTION,
    PROMPT_REWRITE,
    cond_dir,
    list_conditions,
    load_manifest,
    ref_dir,
    reference_root,
    steered_mask_path,
    steered_path,
    validate_run,
)


def test_prompt_rewrite_falls_back_to_target(tmp_path: Path) -> None:
    root = tmp_path
    rdir = ref_dir(root, "c1", 0)
    rdir.mkdir(parents=True)
    (rdir / "target.png").write_bytes(b"t")
    p = steered_path(root, PROMPT_REWRITE, "c1", 0)
    assert p == rdir / "target.png"
    # An explicit prompt_rewrite output wins over the fallback.
    cdir = Path(root) / "conditions" / PROMPT_REWRITE / "c1" / "seed0"
    cdir.mkdir(parents=True)
    (cdir / "steered.png").write_bytes(b"s")
    assert steered_path(root, PROMPT_REWRITE, "c1", 0) == cdir / "steered.png"


def test_no_intervention_can_reuse_source_reference(tmp_path: Path) -> None:
    rdir = ref_dir(tmp_path, "c1", 0)
    rdir.mkdir(parents=True)
    source = rdir / "source.png"
    source.write_bytes(b"s")
    source_mask = rdir / "mask_source.png"
    source_mask.write_bytes(b"m")
    assert steered_path(tmp_path, NO_INTERVENTION, "c1", 0) == cond_dir(tmp_path, NO_INTERVENTION, "c1", 0) / (
        "steered.png"
    )
    (tmp_path / "manifest.json").write_text('{"conditions":{"no_intervention":{"reuse_source_reference":true}}}')

    assert steered_path(tmp_path, NO_INTERVENTION, "c1", 0) == source
    assert steered_mask_path(tmp_path, NO_INTERVENTION, "c1", 0) == source_mask


def test_prompt_rewrite_reuses_target_mask(tmp_path: Path) -> None:
    rdir = ref_dir(tmp_path, "c1", 0)
    rdir.mkdir(parents=True)
    target_mask = rdir / "mask_target.png"
    target_mask.write_bytes(b"m")

    assert steered_mask_path(tmp_path, PROMPT_REWRITE, "c1", 0) == target_mask
    steered_mask = cond_dir(tmp_path, "other", "c1", 0) / "mask_steered.png"
    assert steered_mask_path(tmp_path, "other", "c1", 0) == steered_mask


def test_validate_run_reports_missing(tmp_path: Path) -> None:
    rdir = ref_dir(tmp_path, "c1", 0)
    rdir.mkdir(parents=True)
    for name in ("source.png", "target.png", "mask_source.png", "mask_target.png"):
        (rdir / name).write_bytes(b"x")
    report = validate_run(tmp_path, ["c1", "c2"], [0], conditions=["m"])
    assert report["missing_references"]["count"] == 4  # c2 refs absent
    assert report["missing_steered"]["m"]["count"] == 2
    assert report["complete"] is False


def test_declared_references_root_is_shared_by_a_method_run(tmp_path: Path) -> None:
    references = tmp_path / "refs"
    run = tmp_path / "run"
    run.mkdir()
    (run / "manifest.json").write_text(json.dumps({"references_root": "../refs", "conditions": {"x": {}}}))
    assert reference_root(run) == references.resolve()
    assert ref_dir(run, "c1", 2) == references.resolve() / "references" / "c1" / "seed2"
    (run / "conditions" / "y").mkdir(parents=True)
    assert list_conditions(run) == ["x", "y"]
    assert load_manifest(tmp_path / "missing") == {"name": "missing", "seeds": [], "conditions": {}}
