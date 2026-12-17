"""Prompt JSONL loading utilities."""

from __future__ import annotations

import json
import random
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, overload


@dataclass(frozen=True)
class PromptRecord:
    """One prompt record from a JSONL prompt dataset."""

    id: str
    prompt: str
    metadata: dict[str, Any]


class PromptDataset(Sequence[PromptRecord]):
    """In-memory prompt dataset with deterministic helpers."""

    def __init__(self, records: Iterable[PromptRecord]) -> None:
        self._records = list(records)

    def __len__(self) -> int:
        return len(self._records)

    @overload
    def __getitem__(self, index: int) -> PromptRecord: ...

    @overload
    def __getitem__(self, index: slice) -> Sequence[PromptRecord]: ...

    def __getitem__(self, index: int | slice) -> PromptRecord | Sequence[PromptRecord]:
        return self._records[index]

    def __iter__(self) -> Iterator[PromptRecord]:
        return iter(self._records)

    def prompts(self) -> list[str]:
        """Return prompt text values."""
        return [record.prompt for record in self._records]

    def shuffled(self, seed: int) -> PromptDataset:
        """Return a deterministically shuffled copy."""
        records = list(self._records)
        random.Random(seed).shuffle(records)
        return PromptDataset(records)


def parse_prompt_record(row: dict[str, Any], *, fallback_id: int) -> PromptRecord:
    """Parse one JSON object into a prompt record."""
    if "prompt" not in row:
        raise ValueError("prompt row is missing required key 'prompt'")
    prompt = str(row["prompt"])
    if not prompt:
        raise ValueError("prompt cannot be empty")
    record_id = str(row.get("id", fallback_id))
    metadata = {key: value for key, value in row.items() if key not in {"id", "prompt"}}
    return PromptRecord(id=record_id, prompt=prompt, metadata=metadata)


def load_prompt_jsonl(path: str | Path) -> PromptDataset:
    """Load prompt records from JSONL."""
    path = Path(path)
    records: list[PromptRecord] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                row = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON on line {line_number}: {path}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"prompt row must be an object on line {line_number}: {path}")
            records.append(parse_prompt_record(row, fallback_id=line_number))
    if not records:
        raise ValueError(f"prompt file contains no records: {path}")
    return PromptDataset(records)


def split_prompts(
    dataset: Sequence[PromptRecord],
    *,
    validation_fraction: float = 0.05,
    seed: int = 0,
) -> tuple[PromptDataset, PromptDataset]:
    """Split prompts into deterministic train and validation sets."""
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be in (0, 1)")
    records = list(dataset)
    if len(records) < 2:
        raise ValueError("at least two prompt records are required for a split")
    random.Random(seed).shuffle(records)
    validation_count = max(1, int(round(len(records) * validation_fraction)))
    validation_count = min(validation_count, len(records) - 1)
    validation = records[:validation_count]
    train = records[validation_count:]
    return PromptDataset(train), PromptDataset(validation)


def partition_prompts(
    dataset: Sequence[PromptRecord],
    *,
    validation_fraction: float = 0.025,
    evaluation_fraction: float = 0.025,
    seed: int = 0,
) -> tuple[PromptDataset, PromptDataset, PromptDataset]:
    """Create deterministic, disjoint train/validation/evaluation partitions."""
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be in (0, 1)")
    if not 0.0 < evaluation_fraction < 1.0:
        raise ValueError("evaluation_fraction must be in (0, 1)")
    if validation_fraction + evaluation_fraction >= 1.0:
        raise ValueError("validation and evaluation fractions must sum to less than 1")
    records = list(dataset)
    if len(records) < 3:
        raise ValueError("at least three prompt records are required for a three-way partition")
    random.Random(seed).shuffle(records)
    validation_count = max(1, int(round(len(records) * validation_fraction)))
    evaluation_count = max(1, int(round(len(records) * evaluation_fraction)))
    if validation_count + evaluation_count >= len(records):
        raise ValueError("prompt dataset is too small for the requested three-way partition")
    validation_end = validation_count
    evaluation_end = validation_end + evaluation_count
    validation = records[:validation_end]
    evaluation = records[validation_end:evaluation_end]
    train = records[evaluation_end:]
    return PromptDataset(train), PromptDataset(validation), PromptDataset(evaluation)
