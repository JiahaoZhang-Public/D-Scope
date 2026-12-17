"""Run-directory outputs and record-table inputs shared by the commands.

:func:`write_json` and :func:`write_jsonl` are the package's JSON writers for
run records (indent 2 or one object per line, sorted keys, trailing newline,
parent directories created); the layers above ``train`` use them too.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from dscope.config import save_config
from dscope.runtime import git_commit


def write_json(path: str | Path, data: Mapping[str, Any]) -> None:
    """Write indented (2), key-sorted JSON with a trailing newline, creating the parent directory."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(data), indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_jsonl(path: str | Path, rows: Iterable[Mapping[str, Any]]) -> None:
    """Write one key-sorted JSON object per line, creating the parent directory."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def read_records(path: str | Path, *, keys: Sequence[str] = ()) -> list[dict[str, Any]]:
    """Read a table of records from ``.csv``, ``.jsonl`` or ``.json``.

    A ``.json`` file holds a list of records, or a mapping whose first present key in
    ``keys`` holds that list (for example the ``candidates`` of a grid result). CSV values
    stay strings.
    """
    path = Path(path)
    if path.suffix == ".csv":
        with path.open(newline="", encoding="utf-8") as handle:
            return [dict(row) for row in csv.DictReader(handle)]
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    loaded = json.loads(text)
    if isinstance(loaded, dict):
        key = next((candidate for candidate in keys if candidate in loaded), None)
        if key is None:
            raise ValueError(f"{path}: expected a list or a mapping with one of {list(keys)}")
        loaded = loaded[key]
    if not isinstance(loaded, list) or not all(isinstance(row, dict) for row in loaded):
        raise ValueError(f"{path}: expected a list of records")
    return [dict(row) for row in loaded]


def write_report(path: str | Path, *, title: str, metrics: dict[str, Any], next_milestone: str) -> None:
    """Write a short Markdown run report."""
    lines = [
        f"# {title}",
        "",
        "## Final Metrics",
        "",
    ]
    for key, value in sorted(metrics.items()):
        lines.append(f"- `{key}`: {value}")
    lines.extend(
        [
            "",
            "## Next Milestone",
            "",
            next_milestone,
            "",
        ],
    )
    Path(path).write_text("\n".join(lines), encoding="utf-8")


def persist_run_config(config: dict[str, Any], run_dir: str | Path) -> None:
    """Persist merged config and git metadata."""
    run_dir = Path(run_dir)
    save_config(config, run_dir / "config.yaml")
    (run_dir / "git_commit.txt").write_text(git_commit(), encoding="utf-8")
