"""Shared visual style of the paper's quantitative figures.

The paper's figures share one style: Times-like serif text, a light-grey plot
area with dashed horizontal grid lines, left and bottom spines only, one colour
per SAE family and one marker per generator. The constants below are the
values measured in the paper's PDFs.

Two canvases are used. Fig. 3, Fig. 4 (b, c) and the Fig. 4 legend are drawn on
a 12-inch-wide canvas that LaTeX scales to the text width ("wide" sizes);
the appendix figures are drawn at the 5.5-inch text width ("text" sizes).
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, cast

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

FAMILIES = ("vanilla_l1", "topk", "jumprelu")
FAMILY_LABELS = {"vanilla_l1": "Vanilla L1", "topk": "TopK", "jumprelu": "JumpReLU"}
FAMILY_SHORT = {"vanilla_l1": "L1", "topk": "TopK", "jumprelu": "JumpReLU"}
FAMILY_COLORS = {"vanilla_l1": "#6B7FA3", "topk": "#D9844F", "jumprelu": "#5FA89D"}
FAMILY_MARKERS = {"vanilla_l1": "o", "topk": "s", "jumprelu": "^"}

TEXT = "#303030"
TICK = "#44484B"
SPINE = "#65686B"
SPINE_LIGHT = "#66686B"
GRID = "#C8CBCE"
GRID_LIGHT = "#D2D6DA"
PANEL = "#F7F7F7"
PANEL_LIGHT = "#F8F8F8"
NEUTRAL = "#62666A"
ZERO_LINE = "#7F858A"
REFERENCE = "#555555"

# Times-like serif text; the first available family is used.
SERIF = ["Times New Roman", "Nimbus Roman", "Times", "TeX Gyre Termes", "Liberation Serif", "DejaVu Serif"]

# Font sizes in PostScript points, as measured in the paper's PDFs.
WIDE_TICK = 12.95
WIDE_LABEL = 13.95
TEXT_TICK = 8.22
TEXT_LABEL = 8.97

BASE_RC: dict[str, Any] = {
    "font.family": "serif",
    "font.serif": SERIF,
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "axes.facecolor": PANEL,
    "axes.edgecolor": SPINE,
    "axes.labelcolor": TEXT,
    "axes.titlecolor": TEXT,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "axes.grid": False,
    "text.color": TEXT,
    "xtick.color": TICK,
    "ytick.color": TICK,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "legend.frameon": False,
    "patch.linewidth": 0.0,
}


def wide_rc(**overrides: Any) -> dict[str, Any]:
    """rcParams for the 12-inch canvas (Fig. 3, Fig. 4 panels and legend)."""
    return {
        **BASE_RC,
        "font.size": WIDE_TICK,
        "axes.labelsize": WIDE_LABEL,
        "axes.titlesize": WIDE_LABEL,
        "xtick.labelsize": WIDE_TICK,
        "ytick.labelsize": WIDE_TICK,
        "legend.fontsize": WIDE_TICK,
        "axes.linewidth": 0.85,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "xtick.major.pad": 3.05,
        "ytick.major.pad": 3.06,
        **overrides,
    }


def text_rc(**overrides: Any) -> dict[str, Any]:
    """rcParams for the 5.5-inch text-width canvas (appendix figures)."""
    return {
        **BASE_RC,
        "font.size": TEXT_TICK,
        "axes.labelsize": TEXT_LABEL,
        "axes.titlesize": TEXT_LABEL,
        "xtick.labelsize": TEXT_TICK,
        "ytick.labelsize": TEXT_TICK,
        "legend.fontsize": TEXT_LABEL,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.55,
        "ytick.major.width": 0.55,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.major.pad": 1.91,
        "ytick.major.pad": 2.05,
        **overrides,
    }


@contextmanager
def figure(width_pt: float, height_pt: float, rc: dict[str, Any]) -> Iterator[Figure]:
    """Create a figure of the given size in points under ``rc``; always closed on exit."""
    # matplotlib types rcParams keys as a Literal union; the keys used here are valid rcParams.
    with mpl.rc_context(cast("dict[Any, Any]", rc)):
        fig = plt.figure(figsize=(width_pt / 72.0, height_pt / 72.0))
        try:
            yield fig
        finally:
            plt.close(fig)


def axes_pt(fig: Figure, left: float, top: float, right: float, bottom: float) -> Any:
    """Add axes whose plot area spans the given box, in points from the figure's top-left corner."""
    width, height = fig.get_size_inches() * 72.0
    return fig.add_axes(((left / width), 1.0 - bottom / height, (right - left) / width, (bottom - top) / height))


def text_pt(fig: Figure, x: float, y: float, text: str, **kwargs: Any) -> Any:
    """Place figure text at ``(x, y)`` points from the figure's top-left corner."""
    width, height = fig.get_size_inches() * 72.0
    return fig.text(x / width, 1.0 - y / height, text, **kwargs)


def dashed_grid(axis: Any, color: str, linewidth: float, alpha: float, dashes: tuple[float, float]) -> None:
    """Dashed horizontal grid lines at the major y ticks, drawn below the data."""
    axis.grid(axis="y", color=color, linewidth=linewidth, alpha=alpha, linestyle=(0, dashes))


def save_pdf(fig: Figure, path: Path) -> Path:
    """Write ``fig`` as a PDF without a timestamp, creating parent directories."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="pdf", metadata={"Creator": "D-Scope paper renderer", "CreationDate": None})
    return path
