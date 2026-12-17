"""Rendered figures look like the paper's figures (rasterized comparison).

Slow check of layout and style, complementing the exact value checks of
``test_figures.py``. Both the render and the reference (the paper PDF,
rasterized once with ``pdftoppm -r 72 -gray`` into
``tests/paper/fixtures/reference/raster/``) are 72-dpi grayscale images; the
mean absolute difference and the share of strongly differing pixels must stay
small. Needs Poppler's ``pdftoppm`` and a Times-like font (text metrics differ
otherwise).
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from matplotlib import font_manager
from paper_test_support import PAGE_SIZES
from PIL import Image

pytestmark = pytest.mark.slow

MEAN_ABSOLUTE_DIFFERENCE = 3.0  # grey levels (0-255)
STRONG_DIFFERENCE_SHARE = 0.02  # pixels differing by more than 64 grey levels


def _times_available() -> bool:
    family = ["Times New Roman", "Nimbus Roman", "Times", "TeX Gyre Termes"]
    try:
        font_manager.findfont(font_manager.FontProperties(family=family), fallback_to_default=False)
    except ValueError:
        return False
    return True


def _grey(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("L"), dtype=np.float64)


@pytest.mark.skipif(shutil.which("pdftoppm") is None, reason="needs Poppler's pdftoppm")
@pytest.mark.skipif(not _times_available(), reason="needs a Times-like font for comparable text")
@pytest.mark.parametrize("name", sorted(PAGE_SIZES))
def test_render_matches_the_paper_raster(name: str, rendered_dir: Path, reference_dir: Path, tmp_path: Path) -> None:
    stem = tmp_path / "render"
    subprocess.run(
        ["pdftoppm", "-r", "72", "-gray", "-png", "-singlefile", str(rendered_dir / name), str(stem)], check=True
    )
    ours = _grey(stem.with_suffix(".png"))
    reference = _grey(reference_dir / "raster" / (name.removesuffix(".pdf").replace("/", "-") + ".png"))
    assert abs(ours.shape[0] - reference.shape[0]) <= 1 and abs(ours.shape[1] - reference.shape[1]) <= 1
    height, width = min(ours.shape[0], reference.shape[0]), min(ours.shape[1], reference.shape[1])
    difference = np.abs(ours[:height, :width] - reference[:height, :width])
    assert difference.mean() <= MEAN_ABSOLUTE_DIFFERENCE
    assert (difference > 64).mean() <= STRONG_DIFFERENCE_SHARE
