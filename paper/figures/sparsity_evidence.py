"""Figure 5: realized sparsity and visual evidence of the 150 dictionaries.

Reconstruction. The script that drew the paper's figure was not retained;
this module redraws it from ``dictionary_metrics.csv`` with the geometry and
style measured in the paper PDF:

- (a, b) distribution of mean L0 over the 25 dictionaries (5 layers x 5 input
  settings) of each family and generator: a violin (Gaussian KDE, Scott
  bandwidth), the median (white dot), the interquartile range (thick bar)
  and the observed range (thin bar). TopK is a single point at L0 = 64. The
  shaded band marks the tuning target [64, 100].
- (c, d) DINOv3 coherence versus evidence coverage (%) of every dictionary
  with eligible evidence (148 of 150).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.patches import Rectangle

from paper import style
from paper.datasets import FAMILIES, MODEL_LABELS, MODELS, dictionary_units
from paper.marks import Mark

OUTPUT = Path("app_sae_training") / "app_sae_sparsity_evidence_violin.pdf"
WIDTH, HEIGHT = 396.0, 309.6
TARGET_BAND = (64.0, 100.0)
BAND_COLOR = "#E5EAF0"
TOP_AXES = {"sana": (43.56, 23.217, 192.275, 119.257), "nitro": (241.351, 23.217, 390.065, 119.257)}
BOTTOM_AXES = {"sana": (43.56, 162.475, 192.275, 258.515), "nitro": (241.351, 162.475, 390.065, 258.515)}
LETTERS = {("sparsity", "sana"): "a", ("sparsity", "nitro"): "b", ("evidence", "sana"): "c", ("evidence", "nitro"): "d"}


@dataclass(frozen=True)
class SparsitySummary:
    """Distribution summary of mean L0 for one family and generator."""

    values: tuple[float, ...]
    median: float
    q1: float
    q3: float
    low: float
    high: float


def sparsity_summary(model: str, family: str) -> SparsitySummary:
    """Mean L0 of the 25 dictionaries of one family and generator."""
    values = tuple(sorted(u.l0 for u in dictionary_units() if (u.model, u.family) == (model, family)))
    q1, median, q3 = (float(v) for v in np.percentile(values, [25, 50, 75]))
    return SparsitySummary(values, median, q1, q3, min(values), max(values))


def evidence_points(model: str) -> list[tuple[str, float, float]]:
    """(family, coverage %, DINO coherence) of every dictionary with eligible evidence."""
    return [
        (u.family, 100.0 * u.coverage, u.dino) for u in dictionary_units() if u.model == model and u.dino is not None
    ]


def marks() -> list[Mark]:
    """Summary marks of (a, b) and every point of (c, d)."""
    result = []
    for model in MODELS:
        for position, family in enumerate(FAMILIES):
            summary = sparsity_summary(model, family)
            panel = f"sparsity/{model}"
            if family == "topk":
                result.append(Mark(panel, "topk/point", float(position), summary.median))
                continue
            result += [
                Mark(panel, f"{family}/range", float(position), summary.low, float(position), summary.high),
                Mark(panel, f"{family}/iqr", float(position), summary.q1, float(position), summary.q3),
                Mark(panel, f"{family}/median", float(position), summary.median),
            ]
        result += [Mark(f"evidence/{model}", family, x, y) for family, x, y in evidence_points(model)]
    return result


def _axes(fig: Any, box: tuple[float, float, float, float], title: str) -> Any:
    axis = style.axes_pt(fig, *box)
    axis.set_facecolor(style.PANEL_LIGHT)
    style.dashed_grid(axis, style.GRID, 0.45, 0.65, (4.0, 3.0))
    axis.tick_params(length=2.5, width=0.55, color=style.TICK, labelcolor=style.TICK)
    axis.set_title(title, fontsize=style.TEXT_LABEL, weight="bold", pad=7.0)
    return axis


def _sparsity(fig: Any, model: str) -> None:
    axis = _axes(fig, TOP_AXES[model], f"({LETTERS[('sparsity', model)]}) {MODEL_LABELS[model]}: sparsity")
    axis.axhspan(*TARGET_BAND, color=BAND_COLOR, alpha=0.8, linewidth=0, zorder=0.6)
    for position, family in enumerate(FAMILIES):
        color = style.FAMILY_COLORS[family]
        summary = sparsity_summary(model, family)
        if family == "topk":
            axis.scatter([position], [summary.median], s=28.0, c=color, edgecolors="white", linewidths=0.45, zorder=4)
            continue
        parts = axis.violinplot([summary.values], positions=[position], widths=0.64, showmeans=False, showextrema=False)
        for body in parts["bodies"]:
            body.set_facecolor(color)
            body.set_edgecolor(color)
            body.set_linewidth(0.7)
            body.set_alpha(0.34)
            body.set_zorder(2)
        axis.plot([position, position], [summary.low, summary.high], color=color, linewidth=0.8, zorder=3)
        axis.plot(
            [position, position], [summary.q1, summary.q3], color=color, linewidth=3.2, solid_capstyle="butt", zorder=3
        )
        axis.scatter([position], [summary.median], s=10.0, c="white", edgecolors=color, linewidths=0.45, zorder=4)
    axis.set_xlim(-0.5, 2.5)
    axis.set_ylim(40.0, 240.0)
    axis.set_xticks(range(len(FAMILIES)), [style.FAMILY_SHORT[f] for f in FAMILIES])
    axis.set_yticks([50, 100, 150, 200])
    axis.set_ylabel("Mean $L_0$", labelpad=1.93)


def _evidence(fig: Any, model: str) -> None:
    axis = _axes(fig, BOTTOM_AXES[model], f"({LETTERS[('evidence', model)]}) {MODEL_LABELS[model]}: evidence")
    points = evidence_points(model)
    for family in FAMILIES:
        group = [(x, y) for f, x, y in points if f == family]
        axis.scatter(
            [x for x, _ in group],
            [y for _, y in group],
            s=14.0,
            c=style.FAMILY_COLORS[family],
            edgecolors="white",
            linewidths=0.25,
            alpha=0.82,
            zorder=3,
        )
    axis.set_xlim(-3.0, 103.0)
    axis.set_ylim(0.135, 0.365)
    axis.set_xticks([0, 50, 100])
    axis.set_yticks([0.15, 0.20, 0.25, 0.30, 0.35], ["0.15", "0.20", "0.25", "0.30", "0.35"])
    axis.set_xlabel("Evidence coverage (%)", labelpad=2.91)
    axis.set_ylabel("DINO coherence", labelpad=1.19)


def draw(path: Path) -> Path:
    """Draw Figure 5 to ``path``."""
    with style.figure(WIDTH, HEIGHT, style.text_rc(**{"axes.edgecolor": style.SPINE})) as fig:
        for model in MODELS:
            _sparsity(fig, model)
            _evidence(fig, model)
        for (x0, label_x), family in zip(
            ((114.491, 127.99), (179.238, 192.735), (226.515, 240.012)), FAMILIES, strict=True
        ):
            fig.patches.append(
                Rectangle(
                    (x0 / WIDTH, 1.0 - 299.293 / HEIGHT),
                    9.45 / WIDTH,
                    6.301 / HEIGHT,
                    transform=fig.transFigure,
                    facecolor=style.FAMILY_COLORS[family],
                    linewidth=0,
                )
            )
            style.text_pt(fig, label_x, 299.293, style.FAMILY_LABELS[family], va="baseline", fontsize=style.TEXT_LABEL)
        return style.save_pdf(fig, path)


def render(out_dir: Path) -> list[Path]:
    """Write ``app_sae_training/app_sae_sparsity_evidence_violin.pdf`` under ``out_dir``."""
    return [draw(out_dir / OUTPUT)]
