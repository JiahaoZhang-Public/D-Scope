"""CPU-side pieces of the sweep/attention runner: spatial regions, shard lists and exclusive shard claims.

Regions (all [H, W] bool, from the binary source mask ``mask`` and its 32x32
token mask):

- ``outside``: the standard preservation region, ``~dilate(mask, 12)`` (square
  structuring element, as in ``dscope.bench.metrics.masks``);
- ``outside_tok``: outside the token-grid footprint (token mask upsampled to
  the image by nearest neighbour);
- ``band_12_32``, ``band_32_64``, ``band_64_inf``: the standard outside split
  by the Euclidean distance ``d`` to the nearest mask pixel into ``d <= 32``,
  ``32 < d <= 64`` and ``d > 64`` (the three bands partition ``outside``).

Shard claims are lock files created with ``O_CREAT | O_EXCL`` under
``RUN_ROOT/claims/<mode>/``; a finished shard is its parquet under
``RUN_ROOT/shards/<mode>/``. A claim whose file has not been touched for
``stale_seconds`` (live workers touch it after every batch) can be taken over:
the stale lock is first renamed to a unique tombstone, so only one worker wins
it. ``--reclaim`` on the command line just shortens ``stale_seconds``.
"""

from __future__ import annotations

import contextlib
import os
import socket
import time
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from dscope.bench.metrics.masks import dilate

STRENGTHS = (0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.75, 1.00, 1.50)
RETRIEVALS = ("direct", "contrastive")
ATTENTION_ARMS = ("current", "mask", "mask_rho0")
DILATION_PX = 12
BAND_EDGES = (32.0, 64.0)
REGION_NAMES = ("outside", "outside_tok", "band_12_32", "band_32_64", "band_64_inf")
CHANGE_THRESHOLD = 8  # uint8 levels: max-over-RGB |change| > 8/255


def fold_of(half: str) -> int:
    """Fold 0 is the calibration half, fold 1 the test half."""
    if half not in ("calibration", "test"):
        raise ValueError(f"unknown half {half!r}")
    return 0 if half == "calibration" else 1


def token_footprint(tokens: Any, grid: tuple[int, int], shape: tuple[int, int]) -> NDArray[np.bool_]:
    """Upsample a flattened [grid_h * grid_w] token mask to an [H, W] pixel mask by nearest neighbour."""
    values = np.asarray(tokens, dtype=bool).reshape(grid)
    height, width = shape
    rows = (np.arange(height) * grid[0]) // height
    cols = (np.arange(width) * grid[1]) // width
    return np.asarray(values[rows[:, None], cols[None, :]], dtype=np.bool_)


def distance_to_mask(mask: NDArray[np.bool_]) -> NDArray[np.float64]:
    """Euclidean distance of every pixel to the nearest mask pixel (0 inside; inf for an empty mask)."""
    if not mask.any():
        return np.full(mask.shape, np.inf)
    try:
        from scipy.ndimage import distance_transform_edt

        return np.asarray(distance_transform_edt(~mask), dtype=np.float64)
    except ImportError:  # pragma: no cover - opencv is a declared dependency
        import cv2

        source = (~mask).astype(np.uint8)
        return np.asarray(cv2.distanceTransform(source, cv2.DIST_L2, cv2.DIST_MASK_PRECISE), dtype=np.float64)


def spatial_regions(
    mask: NDArray[np.bool_], tokens: Any, grid: tuple[int, int] = (32, 32)
) -> dict[str, NDArray[np.bool_]]:
    """The outside regions of one source mask (see the module docstring)."""
    outside = ~dilate(mask, DILATION_PX)
    distance = distance_to_mask(mask)
    near, far = BAND_EDGES
    return {
        "outside": outside,
        "outside_tok": ~token_footprint(tokens, grid, mask.shape),
        "band_12_32": outside & (distance <= near),
        "band_32_64": outside & (distance > near) & (distance <= far),
        "band_64_inf": outside & (distance > far),
    }


# ----------------------------------------------------------------------------------------------- shards
def make_shards(mode: str, case_ids: Sequence[str], seeds: Sequence[int], shard_cases: int) -> list[dict[str, Any]]:
    """Seed-major shards of ``shard_cases`` consecutive cases for one seed."""
    if shard_cases <= 0:
        raise ValueError("shard_cases must be positive")
    shards = []
    for seed in seeds:
        for index, start in enumerate(range(0, len(case_ids), shard_cases)):
            shards.append(
                {
                    "name": f"{mode}-s{int(seed)}-{index:03d}",
                    "seed": int(seed),
                    "case_ids": list(case_ids[start : start + shard_cases]),
                }
            )
    return shards


def shard_output(root: Path, mode: str, name: str) -> Path:
    return root / "shards" / mode / f"{name}.parquet"


def claim_path(root: Path, mode: str, name: str) -> Path:
    return root / "claims" / mode / f"{name}.lock"


def _read(path: Path) -> str | None:
    try:
        return path.read_text()
    except FileNotFoundError:
        return None


def try_claim(root: Path, mode: str, name: str, worker: str, *, stale_seconds: float) -> Path | None:
    """Claim an unfinished shard; return the lock path, or None when finished or held by a live worker."""
    if shard_output(root, mode, name).exists():
        return None
    path = claim_path(root, mode, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    held = _read(path)
    if held is not None:
        try:
            age = time.time() - path.stat().st_mtime
        except FileNotFoundError:
            age = None
        if age is not None and age <= stale_seconds:
            return None
        if age is not None:
            tombstone = path.with_name(f"{path.name}.stale-{uuid.uuid4().hex}")
            try:
                os.rename(path, tombstone)
            except FileNotFoundError:
                return None
            if _read(tombstone) != held:
                # Another worker re-claimed it in between: put its fresh lock back and back off.
                with contextlib.suppress(FileExistsError):
                    os.link(tombstone, path)
                tombstone.unlink(missing_ok=True)
                return None
            tombstone.unlink(missing_ok=True)
    try:
        handle = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return None
    try:
        token = f"{worker} {socket.gethostname()} {os.getpid()} {time.time():.3f} {uuid.uuid4().hex}\n"
        os.write(handle, token.encode())
    finally:
        os.close(handle)
    if shard_output(root, mode, name).exists():
        release(path)
        return None
    return path


def heartbeat(path: Path | None) -> None:
    if path is not None:
        with contextlib.suppress(FileNotFoundError):
            os.utime(path)


def release(path: Path | None) -> None:
    if path is not None:
        path.unlink(missing_ok=True)


def next_claim(
    root: Path,
    mode: str,
    shards: Sequence[dict[str, Any]],
    worker: str,
    *,
    stale_seconds: float,
) -> tuple[dict[str, Any], Path] | None:
    """The first claimable shard in task order, with its lock."""
    for shard in shards:
        path = try_claim(root, mode, shard["name"], worker, stale_seconds=stale_seconds)
        if path is not None:
            return shard, path
    return None


def pending_shards(root: Path, mode: str, shards: Sequence[dict[str, Any]]) -> list[str]:
    return [shard["name"] for shard in shards if not shard_output(root, mode, shard["name"]).exists()]
