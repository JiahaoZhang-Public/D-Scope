"""Run-directory I/O of the benchmark runner: lossless PNG writing, resume checks, manifests, JSONL and CSV.

- :class:`ParallelImageWriter` encodes PNGs on worker threads while the next
  batch is generated, with a bounded number of pending writes.
- :func:`valid_png` and :func:`existing_batch_outputs` let an interrupted
  generation resume: a batch whose real rows all have a complete PNG is skipped,
  and truncated PNGs are deleted.
- :func:`append_jsonl` appends generation metadata without duplicating
  ``(case_id, seed)`` rows; :func:`write_manifest` merges the run manifest.
"""

from __future__ import annotations

import csv
import json
from collections import deque
from collections.abc import Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from types import TracebackType
from typing import Any

from dscope.bench.cases import CaseSeed
from dscope.bench.runs import CONDITIONS, STEERED_IMG, cond_dir
from dscope.models.environment import ModelEnvironment
from dscope.steering.generation import adapter_images

__all__ = [
    "ParallelImageWriter",
    "adapter_images",
    "append_jsonl",
    "close_image",
    "condition_metadata_path",
    "existing_batch_outputs",
    "save_image",
    "valid_png",
    "write_csv",
    "write_manifest",
]

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_PNG_IEND = b"\x00\x00\x00\x00IEND\xaeB`\x82"


def valid_png(path: Path) -> bool:
    """Whether ``path`` is a PNG file with a signature and a terminating ``IEND`` chunk."""
    if not path.is_file() or path.stat().st_size < len(_PNG_SIGNATURE) + len(_PNG_IEND):
        return False
    with path.open("rb") as handle:
        if handle.read(len(_PNG_SIGNATURE)) != _PNG_SIGNATURE:
            return False
        handle.seek(-len(_PNG_IEND), 2)
        return handle.read() == _PNG_IEND


def existing_batch_outputs(root: Path, condition: str, batch: Sequence[CaseSeed]) -> tuple[int, int]:
    """Count the real rows of ``batch`` that already have a valid ``steered.png``; delete invalid ones."""
    real_rows = [row for row in batch if not row.padding]
    existing = 0
    for row in real_rows:
        path = cond_dir(root, condition, row.case.case_id, row.seed) / STEERED_IMG
        if valid_png(path):
            existing += 1
        elif path.exists():
            path.unlink()
    return existing, len(real_rows)


def save_image(image: Any, path: Path, compress_level: int = 6) -> None:
    """Save ``image`` as a lossless PNG and close it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        image.save(path, format="PNG", compress_level=compress_level)
    finally:
        close = getattr(image, "close", None)
        if callable(close):
            close()


def close_image(image: Any) -> None:
    """Close a PIL image (or anything with ``close``)."""
    close = getattr(image, "close", None)
    if callable(close):
        close()


class ParallelImageWriter:
    """Bounded lossless PNG writer that overlaps CPU encoding with generation."""

    def __init__(self, *, workers: int = 1, compress_level: int = 6, max_pending: int | None = None) -> None:
        if workers <= 0:
            raise ValueError("PNG writer workers must be positive")
        if not 0 <= compress_level <= 9:
            raise ValueError("PNG compression level must be in [0, 9]")
        self._compress_level = compress_level
        self._max_pending = max_pending or workers * 4
        self._executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="fsgs-png")
        self._pending: deque[Future[None]] = deque()

    def submit(self, image: Any, path: Path) -> None:
        """Queue one image; blocks while ``max_pending`` writes are outstanding."""
        path.parent.mkdir(parents=True, exist_ok=True)
        self._pending.append(self._executor.submit(save_image, image, path, self._compress_level))
        while len(self._pending) >= self._max_pending:
            self._pending.popleft().result()

    def close(self) -> None:
        """Flush and shut the worker threads down."""
        try:
            self.flush()
        finally:
            self._executor.shutdown(wait=True, cancel_futures=False)

    def flush(self) -> None:
        """Wait until every queued image is durable."""
        while self._pending:
            self._pending.popleft().result()

    def __enter__(self) -> ParallelImageWriter:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()


def condition_metadata_path(root: Path, condition: str) -> Path:
    """Generation-metadata JSONL of one condition (``conditions/<name>/generation.jsonl``)."""
    return root / CONDITIONS / condition / "generation.jsonl"


def append_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    """Append rows to a JSONL file, skipping ``(case_id, seed)`` keys it already holds."""
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    existing: set[tuple[str, int]] = set()
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("case_id") is not None and row.get("seed") is not None:
                existing.add((str(row["case_id"]), int(row["seed"])))
    with path.open("a", encoding="utf-8") as handle:
        for row in rows:
            key = None
            if row.get("case_id") is not None and row.get("seed") is not None:
                key = (str(row["case_id"]), int(row["seed"]))
            if key is not None and key in existing:
                continue
            handle.write(json.dumps(dict(row), sort_keys=True) + "\n")
            if key is not None:
                existing.add(key)


def write_manifest(
    root: Path,
    environment: ModelEnvironment,
    conditions: Sequence[str],
    *,
    references_root: str | Path | None = None,
) -> None:
    """Merge the environment identity and ``conditions`` into ``<root>/manifest.json``."""
    path = root / "manifest.json"
    body: dict[str, Any] = {}
    if path.exists():
        loaded = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            body = loaded
    body.update(
        {
            "name": environment.environment_id,
            "generator": environment.model_config["checkpoint"],
            "generator_revision": environment.model_config["revision"],
            "fixed_batch_size": environment.fixed_batch_size,
            "inference_steps": environment.inference["num_inference_steps"],
            "guidance_scale": environment.inference["guidance_scale"],
        }
    )
    if references_root is not None:
        body["references_root"] = str(references_root)
    declared = body.setdefault("conditions", {})
    if not isinstance(declared, dict):
        raise TypeError("manifest conditions must be a mapping")
    for condition in conditions:
        declared.setdefault(condition, {})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(body, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    """Write rows as CSV with the first row's keys as the header."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
