"""SHA-256 digests that bind artifacts (checkpoints, activation caches, indexes) to their inputs.

Used by the evaluation reports, the evidence activation cache and catalog, and
the feature index, which live in different layers; ``dscope.hub`` is importable
from all of them.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path

__all__ = ["ids_sha256", "sha256_file"]


def sha256_file(path: str | Path) -> str:
    """Return the lowercase SHA256 digest of one local file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ids_sha256(values: Sequence[str]) -> str:
    """Return the SHA256 of a list of IDs serialized as compact JSON (order-sensitive)."""
    payload = json.dumps(list(values), separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()
