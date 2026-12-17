"""LAION-COCO prompt dataset helpers: loading the prompt JSONL and materializing it from the Hub.

:func:`prepare_from_huggingface` (``dscope data prepare-prompts``) reads a
Hugging Face dataset split, optionally streamed and column-projected, and
writes the prompt-only JSONL (``{"id", "prompt"}`` rows) plus a provenance
manifest (``prompt-dataset-manifest.v1``) next to it. The paper's
500,000-prompt corpus is released as a file; its record is
``prompt_dataset`` in ``configs/paper/dictionaries/protocol.yaml``.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from dscope.data.prompts import PromptDataset, load_prompt_jsonl
from dscope.hub.digest import sha256_file

__all__ = [
    "PROMPT_MANIFEST_SCHEMA",
    "iter_prompt_rows",
    "load_laion_coco_prompts",
    "prepare_from_huggingface",
    "select_prompt",
    "write_prompt_jsonl",
    "write_prompt_manifest",
]

PROMPT_MANIFEST_SCHEMA = "prompt-dataset-manifest.v1"


def load_laion_coco_prompts(path: str | Path) -> PromptDataset:
    """Load LAION-COCO prompts from the configured JSONL prompt file."""
    return load_prompt_jsonl(path)


def select_prompt(row: Mapping[str, Any], preferred_column: str | None = None) -> str:
    """Select a prompt column from a LAION-COCO-style dataset row."""
    candidates = [preferred_column] if preferred_column else []
    candidates.extend(["TEXT", "caption", "text", "prompt"])
    for column in candidates:
        if column and column in row and row[column]:
            return str(row[column])
    raise KeyError(f"no prompt column found; tried {candidates}")


def iter_prompt_rows(
    rows: Iterable[Mapping[str, Any]],
    *,
    prompt_column: str | None,
    limit: int | None,
) -> Iterable[dict[str, str]]:
    """Yield normalized ``{"id", "prompt"}`` rows; the ID is ``id``, else ``key``, else the row index."""
    for index, row in enumerate(rows):
        if limit is not None and index >= limit:
            break
        record_id = str(row.get("id", row.get("key", index)))
        yield {"id": record_id, "prompt": select_prompt(row, prompt_column)}


def write_prompt_jsonl(rows: Iterable[Mapping[str, str]], output: str | Path) -> int:
    """Write normalized prompt rows to JSONL and return their number."""
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with output.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    if count == 0:
        raise ValueError("no prompt rows were written")
    return count


def write_prompt_manifest(
    output: str | Path,
    *,
    row_count: int,
    dataset: str,
    revision: str | None,
    split: str,
    streaming: bool,
    prompt_column: str | None,
    columns: Sequence[str] | None,
    limit: int | None,
    manifest: str | Path | None = None,
) -> Path:
    """Write the source and output provenance of a prompt JSONL; defaults to ``<output>.manifest.json``."""
    output = Path(output)
    path = Path(manifest) if manifest else output.with_suffix(output.suffix + ".manifest.json")
    value = {
        "record_schema": PROMPT_MANIFEST_SCHEMA,
        "dataset": str(dataset),
        "revision": revision,
        "split": str(split),
        "streaming": bool(streaming),
        "prompt_column": prompt_column,
        "columns": None if columns is None else list(columns),
        "limit": limit,
        "row_count": int(row_count),
        "output_file": output.name,
        "output_sha256": sha256_file(output),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def prepare_from_huggingface(
    *,
    output: str | Path,
    dataset: str = "laion/relaion-coco",
    revision: str | None = None,
    split: str = "train",
    streaming: bool = True,
    token: str | None = None,
    columns: Sequence[str] | None = None,
    prompt_column: str | None = None,
    limit: int | None = None,
    manifest: str | Path | None = None,
) -> int:
    """Load a Hugging Face dataset split, write the prompt JSONL and its manifest, and return the row count."""
    from datasets import load_dataset

    config_kwargs: dict[str, Any] = {}
    if columns:
        config_kwargs["columns"] = list(columns)
    source = load_dataset(dataset, split=split, revision=revision, streaming=streaming, token=token, **config_kwargs)
    rows = iter_prompt_rows(source, prompt_column=prompt_column, limit=limit)
    count = write_prompt_jsonl(rows, output)
    write_prompt_manifest(
        output,
        row_count=count,
        dataset=dataset,
        revision=revision,
        split=split,
        streaming=streaming,
        prompt_column=prompt_column,
        columns=columns,
        limit=limit,
        manifest=manifest,
    )
    return count
