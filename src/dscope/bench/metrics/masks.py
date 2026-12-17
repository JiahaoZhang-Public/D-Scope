"""Region-mask utilities (pure numpy).

Masks are grayscale images where white marks the target region. Region
metrics use the binarized mask (its bounding box, with a margin, for the
SigLIP 2 crop); preservation metrics use the complement of the mask after
dilation, so boundary bleed never contaminates them.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.typing import NDArray

__all__ = ["area_fraction", "bbox_with_margin", "binarize", "dilate", "iou", "load_mask", "patch_coverage"]


def load_mask(path: str | Path, size: tuple[int, int] | None = None) -> NDArray[np.float32]:
    """Load a mask as float32 in [0, 1]; optionally resize to (width, height) with nearest sampling."""
    from PIL import Image

    img = Image.open(path).convert("L")
    if size is not None and img.size != size:
        img = img.resize(size, Image.Resampling.NEAREST)
    return np.asarray(np.asarray(img, dtype=np.float32) / 255.0, dtype=np.float32)


def binarize(mask: NDArray[np.floating], threshold: float = 0.5) -> NDArray[np.bool_]:
    """``mask >= threshold``."""
    return mask >= threshold


def area_fraction(mask_bool: NDArray[np.bool_]) -> float:
    """Fraction of pixels inside the mask."""
    return float(mask_bool.mean())


def dilate(mask_bool: NDArray[np.bool_], radius_px: int) -> NDArray[np.bool_]:
    """Binary dilation with a (2r+1)-square structuring element."""
    if radius_px <= 0:
        return mask_bool.copy()
    out = mask_bool.copy()
    for _ in range(radius_px):
        padded = np.pad(out, 1, mode="constant", constant_values=False)
        out = (
            padded[1:-1, 1:-1]
            | padded[:-2, 1:-1]
            | padded[2:, 1:-1]
            | padded[1:-1, :-2]
            | padded[1:-1, 2:]
            | padded[:-2, :-2]
            | padded[:-2, 2:]
            | padded[2:, :-2]
            | padded[2:, 2:]
        )
    return np.asarray(out, dtype=np.bool_)


def iou(a_bool: NDArray[np.bool_], b_bool: NDArray[np.bool_]) -> float:
    """Intersection over union; 0 when both masks are empty."""
    union = np.logical_or(a_bool, b_bool).sum()
    if union == 0:
        return 0.0
    return float(np.logical_and(a_bool, b_bool).sum() / union)


def bbox_with_margin(mask_bool: NDArray[np.bool_], margin_frac: float) -> tuple[int, int, int, int]:
    """Tight bounding box of the mask, expanded by margin_frac of its size.

    Returns (left, top, right, bottom) in pixel coordinates, clamped to the
    image. Raises ValueError on an empty mask.
    """
    ys, xs = np.nonzero(mask_bool)
    if len(xs) == 0:
        raise ValueError("empty mask has no bounding box")
    h, w = mask_bool.shape
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    mx = int(round((x1 - x0) * margin_frac))
    my = int(round((y1 - y0) * margin_frac))
    return (max(0, x0 - mx), max(0, y0 - my), min(w, x1 + mx), min(h, y1 + my))


def patch_coverage(mask_bool: NDArray[np.bool_], grid_h: int, grid_w: int) -> NDArray[np.float32]:
    """Mean mask coverage per patch on a (grid_h, grid_w) grid."""
    h, w = mask_bool.shape
    ys = np.linspace(0, h, grid_h + 1).astype(int)
    xs = np.linspace(0, w, grid_w + 1).astype(int)
    cover = np.zeros((grid_h, grid_w), dtype=np.float32)
    m = mask_bool.astype(np.float32)
    for i in range(grid_h):
        for j in range(grid_w):
            cell = m[ys[i] : ys[i + 1], xs[j] : xs[j + 1]]
            cover[i, j] = float(cell.mean()) if cell.size else 0.0
    return cover
