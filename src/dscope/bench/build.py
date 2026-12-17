"""Compile the authored target specifications into the frozen benchmark records.

Deterministic: the same specs always produce the same ``benchmark.jsonl`` and
``splits.json`` (the packaged files under ``benchmarks/fsgs/`` are this build of
``benchmarks/fsgs/specs/``). Contexts ctx01-ctx05 are the under-specified
realizations of scenes 1-5; ctx06-ctx10 are the explicit-conflict realizations
of the same scenes, so each scene yields one matched difficulty pair.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from dscope.bench.schema import (
    DEV_TARGETS_PER_TOPIC,
    EXPLICIT_CONFLICT,
    SCENES_PER_TARGET,
    TARGETS_PER_TOPIC,
    TOPICS,
    UNDER_SPECIFIED,
    BenchmarkCase,
    save_cases,
    validate_dataset,
)

__all__ = ["REQUIRED_TARGET_KEYS", "build", "compile_target", "load_spec", "spec_errors"]

REQUIRED_TARGET_KEYS = (
    "id",
    "region",
    "source_concept",
    "target_concept",
    "instruction",
    "vqa_source",
    "vqa_target",
    "prompt_us",
    "prompt_ec",
    "prompt_tgt",
    "scenes",
)


def load_spec(path: str | Path) -> dict[str, Any]:
    """Read one topic specification YAML."""
    with open(path, encoding="utf-8") as f:
        loaded: dict[str, Any] = yaml.safe_load(f)
    return loaded


def spec_errors(spec: dict[str, Any], topic: str) -> list[str]:
    """Validate one topic specification against the authoring rules."""
    errs: list[str] = []
    if spec.get("topic") != topic:
        errs.append(f"{topic}: spec topic field is {spec.get('topic')!r}")
    targets = spec.get("targets") or []
    if len(targets) != TARGETS_PER_TOPIC:
        errs.append(f"{topic}: expected {TARGETS_PER_TOPIC} targets, found {len(targets)}")
    seen_ids: set[str] = set()
    for t in targets:
        tid = t.get("id", "<missing id>")
        for key in REQUIRED_TARGET_KEYS:
            if key not in t or t[key] in (None, "", []):
                errs.append(f"{tid}: missing spec key {key!r}")
        if tid in seen_ids:
            errs.append(f"{tid}: duplicate target id")
        seen_ids.add(tid)
        if not str(tid).startswith(f"{topic}-"):
            errs.append(f"{tid}: id must start with '{topic}-'")
        scenes = t.get("scenes") or []
        if len(scenes) != SCENES_PER_TARGET:
            errs.append(f"{tid}: expected {SCENES_PER_TARGET} scenes, found {len(scenes)}")
        if len(set(scenes)) != len(scenes):
            errs.append(f"{tid}: duplicate scenes")
        for key in ("prompt_us", "prompt_ec", "prompt_tgt"):
            if "{scene}" not in t.get(key, ""):
                errs.append(f"{tid}: {key} must contain a {{scene}} slot")
        if t.get("prompt_us") == t.get("prompt_ec"):
            errs.append(f"{tid}: prompt_ec must differ from prompt_us")
        if t.get("prompt_tgt") in (t.get("prompt_us"), t.get("prompt_ec")):
            errs.append(f"{tid}: prompt_tgt must differ from source prompts")
        for key in ("vqa_source", "vqa_target"):
            if not str(t.get(key, "")).endswith("?"):
                errs.append(f"{tid}: {key} must end with '?'")
    return errs


def compile_target(t: dict[str, Any], topic: str, split: str) -> list[BenchmarkCase]:
    """Compile one target's five scenes into ten records sorted by ``case_id``."""
    cases: list[BenchmarkCase] = []
    scenes: list[str] = t["scenes"]
    for i, scene in enumerate(scenes):
        common = dict(
            topic=topic,
            target_id=t["id"],
            split=split,
            region_concept=t["region"],
            steering_instruction=t["instruction"],
            target_concept=t["target_concept"],
            target_prompt=t["prompt_tgt"].format(scene=scene),
            vqa_target_question=t["vqa_target"],
        )
        cases.append(
            BenchmarkCase(
                case_id=f"{t['id']}-ctx{i + 1:02d}",
                difficulty=UNDER_SPECIFIED,
                source_prompt=t["prompt_us"].format(scene=scene),
                source_conflict_concept=None,
                vqa_source_question=None,
                **common,
            )
        )
        cases.append(
            BenchmarkCase(
                case_id=f"{t['id']}-ctx{i + 1 + SCENES_PER_TARGET:02d}",
                difficulty=EXPLICIT_CONFLICT,
                source_prompt=t["prompt_ec"].format(scene=scene),
                source_conflict_concept=t["source_concept"],
                vqa_source_question=t["vqa_source"],
                **common,
            )
        )
    return sorted(cases, key=lambda c: c.case_id)


def build(specs_dir: str | Path, out_dir: str | Path) -> tuple[list[BenchmarkCase], dict[str, Any]]:
    """Compile all topic specs into ``out_dir``; raises ValueError on any validation error."""
    specs_dir, out_dir = Path(specs_dir), Path(out_dir)
    all_errs: list[str] = []
    cases: list[BenchmarkCase] = []
    splits: dict[str, list[str]] = {"dev": [], "test": []}

    for topic in TOPICS:
        spec = load_spec(specs_dir / f"{topic}.yaml")
        all_errs.extend(spec_errors(spec, topic))
        if all_errs:
            continue
        for idx, t in enumerate(spec["targets"]):
            # Development targets are the first four authored per topic,
            # fixed a priori before any images were generated.
            split = "dev" if idx < DEV_TARGETS_PER_TOPIC else "test"
            splits[split].append(t["id"])
            cases.extend(compile_target(t, topic, split))

    if all_errs:
        raise ValueError("spec validation failed:\n" + "\n".join(all_errs))

    dataset_errs = validate_dataset(cases)
    if dataset_errs:
        raise ValueError("dataset validation failed:\n" + "\n".join(dataset_errs))

    out_dir.mkdir(parents=True, exist_ok=True)
    save_cases(cases, out_dir / "benchmark.jsonl")
    splits_payload = {
        "rule": "first four targets per topic are development; the rest are test",
        "dev_targets": splits["dev"],
        "test_targets": splits["test"],
    }
    with open(out_dir / "splits.json", "w", encoding="utf-8") as f:
        json.dump(splits_payload, f, indent=2)
        f.write("\n")
    return cases, splits_payload
