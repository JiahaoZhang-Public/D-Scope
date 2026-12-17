"""Visual-token crop geometry: square crops centred on one cell of the token grid.

The semantic-coherence evaluator (``dscope.evaluate.coherence``) and the feature
evidence pipeline (``dscope.evidence``) crop the same token-centred patches, so
the geometry is defined here, in the lower of the two layers.
``dscope.evidence.patches`` re-exports both functions.
"""

from __future__ import annotations

import math
from typing import Any

__all__ = ["crop_token_patch", "infer_square_grid"]


def infer_square_grid(token_count: int) -> tuple[int, int]:
    """Infer a square visual-token grid from token count."""
    side = int(math.sqrt(token_count))
    if side * side != token_count:
        raise ValueError(f"token_count is not a square grid: {token_count}")
    return side, side


def crop_token_patch(
    image: Any,
    token_index: int,
    *,
    grid_shape: tuple[int, int],
    crop_scale: float = 4.0,
) -> Any:
    """Crop an image region centered on a visual token.

    ``image`` is PIL-like (``width``, ``height`` and ``crop(box)``). The crop is a
    square of edge ``crop_scale * max(cell_width, cell_height)`` centred on the
    token's grid cell (row-major token order), with Python ``round`` on each box
    coordinate and clipped to the image without padding.
    """
    grid_h, grid_w = grid_shape
    if not 0 <= token_index < grid_h * grid_w:
        raise ValueError(f"token_index out of range for grid: {token_index}")
    if crop_scale <= 0:
        raise ValueError("crop_scale must be positive")

    row = token_index // grid_w
    col = token_index % grid_w
    patch_w = image.width / grid_w
    patch_h = image.height / grid_h
    center_x = (col + 0.5) * patch_w
    center_y = (row + 0.5) * patch_h
    edge = max(patch_w, patch_h) * crop_scale
    left = max(0, int(round(center_x - edge / 2)))
    top = max(0, int(round(center_y - edge / 2)))
    right = min(image.width, int(round(center_x + edge / 2)))
    bottom = min(image.height, int(round(center_y + edge / 2)))
    return image.crop((left, top, right, bottom))
