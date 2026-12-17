"""Run-directory contract shared by the benchmark runner and the evaluator.

The runner materializes this layout; compatible external runners may do the
same, and the evaluator consumes it::

    <run_root>/
      manifest.json                # {"name", "generator", "seeds": [...],
                                   #  "conditions": {name: {meta...}}}
      references/<case_id>/seed<S>/
          source.png               # G(source_prompt, noise_S)
          target.png               # G(target_prompt, noise_S), same noise
          mask_source.png          # realized region mask (white = region)
          mask_target.png          # target-image mask (Oracle Dense only)
      conditions/<name>/<case_id>/seed<S>/
          steered.png              # G(source_prompt, noise_S; intervention)
          mask_steered.png         # optional: region mask re-computed on
                                   # steered.png

Anchor conditions may point to deterministic references. ``prompt_rewrite``
(the machine key of the Oracle Prompt baseline: the benchmark target prompt with
the same noise) falls back to the target reference, and a manifest-marked
``no_intervention`` condition falls back to the source reference. A run may
declare ``references_root`` in its manifest to read the references of another
run directory.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

__all__ = [
    "CONDITIONS",
    "MASK_SOURCE",
    "MASK_STEERED",
    "MASK_TARGET",
    "NO_INTERVENTION",
    "PROMPT_REWRITE",
    "REFERENCES",
    "SOURCE_IMG",
    "STEERED_IMG",
    "TARGET_IMG",
    "cond_dir",
    "list_conditions",
    "load_manifest",
    "ref_dir",
    "reference_root",
    "steered_mask_path",
    "steered_path",
    "validate_run",
]

REFERENCES = "references"
CONDITIONS = "conditions"
SOURCE_IMG = "source.png"
TARGET_IMG = "target.png"
MASK_SOURCE = "mask_source.png"
MASK_TARGET = "mask_target.png"
STEERED_IMG = "steered.png"
MASK_STEERED = "mask_steered.png"

NO_INTERVENTION = "no_intervention"
# Machine key of the Oracle Prompt baseline (kept for file-format compatibility).
PROMPT_REWRITE = "prompt_rewrite"


def ref_dir(root: str | Path, case_id: str, seed: int) -> Path:
    """Reference directory of one case and seed (after resolving ``references_root``)."""
    return reference_root(root) / REFERENCES / case_id / f"seed{seed}"


def reference_root(root: str | Path) -> Path:
    """Resolve an optional shared reference root declared by a run manifest."""
    root = Path(root)
    manifest = load_manifest(root)
    declared = manifest.get("references_root")
    if not declared:
        return root
    path = Path(str(declared)).expanduser()
    return path if path.is_absolute() else (root / path).resolve()


def cond_dir(root: str | Path, condition: str, case_id: str, seed: int) -> Path:
    """Output directory of one condition, case and seed."""
    return Path(root) / CONDITIONS / condition / case_id / f"seed{seed}"


def steered_path(root: str | Path, condition: str, case_id: str, seed: int) -> Path:
    """Resolve a materialized intervention or a declared reference anchor."""
    p = cond_dir(root, condition, case_id, seed) / STEERED_IMG
    if condition == PROMPT_REWRITE and not p.exists():
        return ref_dir(root, case_id, seed) / TARGET_IMG
    if condition == NO_INTERVENTION and not p.exists():
        metadata = load_manifest(root).get("conditions", {}).get(condition, {})
        if metadata.get("reuse_source_reference") is True:
            return ref_dir(root, case_id, seed) / SOURCE_IMG
    return p


def steered_mask_path(root: str | Path, condition: str, case_id: str, seed: int) -> Path:
    """Resolve the steered-image region mask, falling back to the anchors' reference masks."""
    path = cond_dir(root, condition, case_id, seed) / MASK_STEERED
    if path.exists():
        return path
    if condition == PROMPT_REWRITE:
        return ref_dir(root, case_id, seed) / MASK_TARGET
    if condition == NO_INTERVENTION:
        metadata = load_manifest(root).get("conditions", {}).get(condition, {})
        if metadata.get("reuse_source_reference") is True:
            return ref_dir(root, case_id, seed) / MASK_SOURCE
    return path


def load_manifest(root: str | Path) -> dict[str, Any]:
    """Read ``<root>/manifest.json``; a missing manifest reads as an empty run."""
    path = Path(root) / "manifest.json"
    if not path.exists():
        return {"name": Path(root).name, "seeds": [], "conditions": {}}
    with open(path, encoding="utf-8") as f:
        loaded: dict[str, Any] = json.load(f)
    return loaded


def list_conditions(root: str | Path) -> list[str]:
    """Conditions materialized under ``conditions/`` or declared in the manifest."""
    cdir = Path(root) / CONDITIONS
    found = sorted(p.name for p in cdir.iterdir() if p.is_dir()) if cdir.exists() else []
    manifest = load_manifest(root)
    declared = list(manifest.get("conditions", {}))
    return sorted(set(found) | set(declared))


def validate_run(
    root: str | Path,
    case_ids: list[str],
    seeds: list[int],
    conditions: list[str] | None = None,
    max_examples: int = 10,
) -> dict[str, Any]:
    """Report missing reference and condition files without failing."""
    root = Path(root)
    conditions = conditions if conditions is not None else list_conditions(root)
    report: dict[str, Any] = {"root": str(root), "seeds": seeds, "conditions": conditions}

    missing_refs: list[str] = []
    for case_id in case_ids:
        for seed in seeds:
            rdir = ref_dir(root, case_id, seed)
            for name in (SOURCE_IMG, TARGET_IMG, MASK_SOURCE, MASK_TARGET):
                if not (rdir / name).exists():
                    missing_refs.append(str(rdir / name))
    report["missing_references"] = {
        "count": len(missing_refs),
        "examples": missing_refs[:max_examples],
    }

    per_condition: dict[str, dict[str, Any]] = {}
    for cond in conditions:
        missing: list[str] = []
        for case_id in case_ids:
            for seed in seeds:
                if not steered_path(root, cond, case_id, seed).exists():
                    missing.append(f"{case_id}/seed{seed}")
        per_condition[cond] = {"count": len(missing), "examples": missing[:max_examples]}
    report["missing_steered"] = per_condition
    report["complete"] = report["missing_references"]["count"] == 0 and all(
        v["count"] == 0 for v in per_condition.values()
    )
    return report
