"""FSGS-Bench record schema, JSONL I/O and dataset-level validation.

One :class:`BenchmarkCase` is one frozen benchmark record: a source prompt, the
region to edit, the target concept that serves as the retrieval query, the
target prompt of the Oracle Prompt baseline and the frozen yes/no questions of
the full protocol. ``benchmarks/fsgs/DATASHEET.md`` describes the fields.
The record layout, the JSONL encoding and every validation rule are those of
the implementation behind the paper results.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

__all__ = [
    "CONTEXTS_PER_TARGET",
    "DEV_TARGETS_PER_TOPIC",
    "DIFFICULTIES",
    "EXPLICIT_CONFLICT",
    "SCENES_PER_TARGET",
    "SPLITS",
    "TARGETS_PER_TOPIC",
    "TOPICS",
    "UNDER_SPECIFIED",
    "BenchmarkCase",
    "case_errors",
    "cases_by_id",
    "load_cases",
    "save_cases",
    "validate_dataset",
]

TOPICS: tuple[str, ...] = ("color", "material", "texture", "appearance", "state")
UNDER_SPECIFIED = "under-specified"
EXPLICIT_CONFLICT = "explicit-conflict"
DIFFICULTIES: tuple[str, ...] = (UNDER_SPECIFIED, EXPLICIT_CONFLICT)
SPLITS: tuple[str, ...] = ("dev", "test")

TARGETS_PER_TOPIC = 20
SCENES_PER_TARGET = 5
CONTEXTS_PER_TARGET = 2 * SCENES_PER_TARGET
DEV_TARGETS_PER_TOPIC = 4


@dataclass(frozen=True)
class BenchmarkCase:
    """One frozen benchmark record (fields in ``benchmarks/fsgs/DATASHEET.md``)."""

    case_id: str
    topic: str
    target_id: str
    difficulty: str
    split: str
    source_prompt: str
    region_concept: str
    steering_instruction: str
    target_concept: str
    source_conflict_concept: str | None
    target_prompt: str
    vqa_target_question: str
    vqa_source_question: str | None

    def to_dict(self) -> dict[str, Any]:
        """Return the record as a mapping in field order (the JSONL key order)."""
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> BenchmarkCase:
        """Build a record from a mapping; ``None`` conflict fields stay ``None``."""
        return cls(
            case_id=str(d["case_id"]),
            topic=str(d["topic"]),
            target_id=str(d["target_id"]),
            difficulty=str(d["difficulty"]),
            split=str(d["split"]),
            source_prompt=str(d["source_prompt"]),
            region_concept=str(d["region_concept"]),
            steering_instruction=str(d["steering_instruction"]),
            target_concept=str(d["target_concept"]),
            source_conflict_concept=(
                None if d.get("source_conflict_concept") is None else str(d["source_conflict_concept"])
            ),
            target_prompt=str(d["target_prompt"]),
            vqa_target_question=str(d["vqa_target_question"]),
            vqa_source_question=None if d.get("vqa_source_question") is None else str(d["vqa_source_question"]),
        )


def case_errors(case: BenchmarkCase) -> list[str]:
    """Field-level validation for one record."""
    errs: list[str] = []
    if case.topic not in TOPICS:
        errs.append(f"{case.case_id}: unknown topic {case.topic!r}")
    if case.difficulty not in DIFFICULTIES:
        errs.append(f"{case.case_id}: unknown difficulty {case.difficulty!r}")
    if case.split not in SPLITS:
        errs.append(f"{case.case_id}: unknown split {case.split!r}")
    if not case.case_id.startswith(case.target_id):
        errs.append(f"{case.case_id}: case_id does not extend target_id {case.target_id!r}")
    for field in (
        "source_prompt",
        "region_concept",
        "steering_instruction",
        "target_concept",
        "target_prompt",
        "vqa_target_question",
    ):
        if not getattr(case, field):
            errs.append(f"{case.case_id}: empty field {field!r}")
    if not case.vqa_target_question.endswith("?"):
        errs.append(f"{case.case_id}: vqa_target_question must end with '?'")
    if case.difficulty == EXPLICIT_CONFLICT:
        if not case.source_conflict_concept:
            errs.append(f"{case.case_id}: explicit-conflict requires source_conflict_concept")
        if not case.vqa_source_question or not case.vqa_source_question.endswith("?"):
            errs.append(f"{case.case_id}: explicit-conflict requires a vqa_source_question ending with '?'")
    else:
        if case.source_conflict_concept is not None or case.vqa_source_question is not None:
            errs.append(f"{case.case_id}: under-specified must have null conflict fields")
    if case.source_prompt == case.target_prompt:
        errs.append(f"{case.case_id}: source_prompt equals target_prompt")
    return errs


def validate_dataset(cases: list[BenchmarkCase]) -> list[str]:
    """Dataset-level invariants for the compiled benchmark."""
    errs: list[str] = []
    for case in cases:
        errs.extend(case_errors(case))

    ids = [c.case_id for c in cases]
    if len(set(ids)) != len(ids):
        errs.append("duplicate case_ids present")

    expected_total = len(TOPICS) * TARGETS_PER_TOPIC * CONTEXTS_PER_TARGET
    if len(cases) != expected_total:
        errs.append(f"expected {expected_total} cases, found {len(cases)}")

    by_topic: dict[str, list[BenchmarkCase]] = {t: [] for t in TOPICS}
    for c in cases:
        by_topic.setdefault(c.topic, []).append(c)
    for topic, rows in by_topic.items():
        targets = {c.target_id for c in rows}
        if len(targets) != TARGETS_PER_TOPIC:
            errs.append(f"topic {topic}: expected {TARGETS_PER_TOPIC} targets, found {len(targets)}")
        for target in sorted(targets):
            trows = [c for c in rows if c.target_id == target]
            n_us = sum(c.difficulty == UNDER_SPECIFIED for c in trows)
            n_ec = sum(c.difficulty == EXPLICIT_CONFLICT for c in trows)
            if (n_us, n_ec) != (SCENES_PER_TARGET, SCENES_PER_TARGET):
                errs.append(f"target {target}: difficulty split is {n_us}/{n_ec}, expected 5/5")
            if len({c.split for c in trows}) != 1:
                errs.append(f"target {target}: mixed splits inside one target")

    dev_targets = {c.target_id for c in cases if c.split == "dev"}
    if len(dev_targets) != len(TOPICS) * DEV_TARGETS_PER_TOPIC:
        errs.append(f"expected {len(TOPICS) * DEV_TARGETS_PER_TOPIC} dev targets, found {len(dev_targets)}")
    return errs


def load_cases(path: str | Path) -> list[BenchmarkCase]:
    """Read benchmark records from a JSONL file (blank lines are skipped)."""
    cases = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                cases.append(BenchmarkCase.from_dict(json.loads(line)))
    return cases


def save_cases(cases: list[BenchmarkCase], path: str | Path) -> None:
    """Write benchmark records as JSONL, one ``ensure_ascii=False`` object per line."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for case in cases:
            f.write(json.dumps(case.to_dict(), ensure_ascii=False) + "\n")


def cases_by_id(cases: list[BenchmarkCase]) -> dict[str, BenchmarkCase]:
    """Index records by ``case_id``."""
    return {c.case_id: c for c in cases}
