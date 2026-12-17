"""Figure 3: dictionary quality of the 150 SAEs (reconstruction, utilization, evidence coverage).

Reconstruction. The script that drew the paper's figure was not retained;
this module redraws it from ``dictionary_metrics.csv`` with the geometry,
style and data transformations measured in the paper PDF:

- (a) raw-space EV versus dictionary utilization (%), for the 120 dictionaries
  with a raw-space EV (LayerNorm has none);
- (b) utilization (%) versus visual-evidence coverage (%), all 150;
- (c) utilization gain (percentage points) of mean and geometric-median
  centering over the matched uncentered dictionary, per generator, layer and
  family, with the family median as a horizontal bar;
- (d) median coverage (%) over the ten generator x layer settings of each
  family and input setting; the two highest medians are outlined.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from paper import style
from paper.datasets import FAMILIES, INPUTS, LAYERS, MODELS, dictionary_unit, dictionary_units
from paper.marks import Mark

OUTPUT = Path("fig3_sae_training") / "training_recipe.pdf"
WIDTH, HEIGHT = 864.0, 237.6
MODEL_MARKERS = {"sana": "o", "nitro": "s"}
MODEL_LABELS = {"sana": "SANA-Sprint", "nitro": "Nitro-1-PixArt"}
CENTERINGS = ("mean_center_mean", "mean_center_geometric_median")
HEATMAP_ROWS = {
    "none": "None",
    "mean_center_mean": "Mean",
    "mean_center_geometric_median": "Geo.",
    "layernorm_sqrt_d": "LN",
    "rms": "RMS",
}
HEATMAP_COLORS = LinearSegmentedColormap.from_list("coverage", ["#F2F5F7", "#BAD0D9", "#618496"])
HEATMAP_TEXT = "#243844"
CELL_BASELINE = 0.2043  # cell-text baseline below the row centre, in rows

# Panel (c) horizontal layout, in category units.
FAMILY_OFFSET = {"vanilla_l1": -0.23, "topk": 0.0, "jumprelu": 0.23}
LAYER_STEP = 0.023
MODEL_OFFSET = {"sana": -0.012, "nitro": 0.012}
MEDIAN_HALF_WIDTH = 0.075


@dataclass(frozen=True)
class Point:
    """One plotted marker in data coordinates."""

    model: str
    family: str
    x: float
    y: float


def reconstruction_points() -> list[Point]:
    """Panel (a): raw-space EV versus utilization (%)."""
    return [
        Point(unit.model, unit.family, unit.ev_raw, 100.0 * unit.utilization)
        for unit in dictionary_units()
        if unit.ev_raw is not None
    ]


def evidence_points() -> list[Point]:
    """Panel (b): utilization (%) versus evidence coverage (%)."""
    return [
        Point(unit.model, unit.family, 100.0 * unit.utilization, 100.0 * unit.coverage) for unit in dictionary_units()
    ]


@dataclass(frozen=True)
class CenteringGain:
    """Utilization gain (percentage points) of one centered dictionary over its uncentered match."""

    model: str
    layer: int
    family: str
    centering: str
    gain: float

    @property
    def x(self) -> float:
        """Centering category plus family, layer and generator offsets."""
        return (
            CENTERINGS.index(self.centering)
            + FAMILY_OFFSET[self.family]
            + (LAYERS.index(self.layer) - 2) * LAYER_STEP
            + MODEL_OFFSET[self.model]
        )


def centering_gains() -> list[CenteringGain]:
    """Panel (c): 2 centerings x 3 families x 2 generators x 5 layers."""
    gains = []
    for centering in CENTERINGS:
        for family in FAMILIES:
            for model in MODELS:
                for layer in LAYERS:
                    centered = dictionary_unit(model, layer, family, centering).utilization
                    uncentered = dictionary_unit(model, layer, family, "none").utilization
                    gains.append(CenteringGain(model, layer, family, centering, 100.0 * (centered - uncentered)))
    return gains


def centering_medians() -> dict[tuple[str, str], float]:
    """Median utilization gain per (family, centering) over generators and layers."""
    gains = centering_gains()
    return {
        (family, centering): statistics.median(g.gain for g in gains if (g.family, g.centering) == (family, centering))
        for family in FAMILIES
        for centering in CENTERINGS
    }


def median_coverage() -> dict[tuple[str, str], float]:
    """Panel (d): median coverage (%) per (input setting, family) over generators and layers."""
    return {
        (normalization, family): statistics.median(
            100.0 * unit.coverage
            for unit in dictionary_units()
            if (unit.normalization, unit.family) == (normalization, family)
        )
        for normalization in INPUTS
        for family in FAMILIES
    }


def top_cells(count: int = 2) -> list[tuple[str, str]]:
    """The ``count`` (input setting, family) cells with the highest median coverage."""
    medians = median_coverage()
    return sorted(medians, key=lambda key: medians[key], reverse=True)[:count]


def marks() -> list[Mark]:
    """Every plotted value; (d) holds the displayed integer medians and the outlined block's corners."""
    result = [Mark("a", f"{p.model}/{p.family}", p.x, p.y) for p in reconstruction_points()]
    result += [Mark("b", f"{p.model}/{p.family}", p.x, p.y) for p in evidence_points()]
    result += [Mark("c", f"{g.model}/{g.family}", g.x, g.gain) for g in centering_gains()]
    result += [
        Mark("c_median", family, CENTERINGS.index(centering) + FAMILY_OFFSET[family], median)
        for (family, centering), median in centering_medians().items()
    ]
    result += [
        Mark("d", f"{normalization}/{family}", float(FAMILIES.index(family)), float(f"{median:.0f}"))
        for (normalization, family), median in median_coverage().items()
    ]
    rows = sorted(INPUTS.index(n) for n, _ in top_cells())
    columns = sorted(FAMILIES.index(f) for _, f in top_cells())
    result += [
        Mark("d_outline", "cells", float(columns[0]), float(rows[0])),
        Mark("d_outline", "cells", float(columns[-1] + 1), float(rows[-1] + 1)),
    ]
    return result


def _scatter(axis: Any, points: list[Point], area: float, alpha: float, ring: float) -> None:
    for model in MODELS:
        for family in FAMILIES:
            group = [p for p in points if (p.model, p.family) == (model, family)]
            color = style.FAMILY_COLORS[family]
            if model == "nitro":
                axis.scatter(
                    [p.x for p in group],
                    [p.y for p in group],
                    s=area,
                    marker="s",
                    facecolors="none",
                    edgecolors=color,
                    linewidths=ring,
                    alpha=alpha,
                    zorder=3,
                )
            else:
                axis.scatter(
                    [p.x for p in group],
                    [p.y for p in group],
                    s=area,
                    marker="o",
                    c=color,
                    edgecolors="white",
                    linewidths=0.3,
                    alpha=alpha,
                    zorder=3,
                )


def _panel(fig: Any, left: float, right: float, title: str) -> Any:
    axis = style.axes_pt(fig, left, 41.577, right, 155.627)
    axis.set_facecolor(style.PANEL)
    style.dashed_grid(axis, style.GRID, 0.65, 0.65, (4.0, 3.0))
    axis.tick_params(length=3.0, width=0.7, color=style.TICK, labelcolor=style.TICK)
    axis.set_title(title, fontsize=style.WIDE_LABEL, weight="bold", pad=12.0)
    return axis


def _legend(fig: Any) -> None:
    def text(x: float, baseline: float, label: str, bold: bool = False) -> None:
        style.text_pt(
            fig,
            x,
            baseline,
            label,
            ha="left",
            va="baseline",
            fontsize=style.WIDE_TICK,
            weight="bold" if bold else "normal",
        )

    def marker(x: float, y: float, symbol: str, **kwargs: Any) -> None:
        fig.lines.append(
            Line2D(
                [x / WIDTH],
                [1.0 - y / HEIGHT],
                transform=fig.transFigure,
                marker=symbol,
                markersize=5.8,
                markeredgewidth=1.0,
                markeredgecolor=style.NEUTRAL,
                linestyle="none",
                **kwargs,
            )
        )

    text(188.011, 204.501, "SAE family", bold=True)
    for (x0, label_x), family in zip(
        ((188.014, 208.161), (275.686, 295.832), (338.125, 358.271)), FAMILIES, strict=True
    ):
        fig.patches.append(
            Rectangle(
                (x0 / WIDTH, 1.0 - 221.447 / HEIGHT),
                13.65 / WIDTH,
                9.1 / HEIGHT,
                transform=fig.transFigure,
                facecolor=style.FAMILY_COLORS[family],
                linewidth=0,
            )
        )
        text(label_x, 221.447, style.FAMILY_LABELS[family])
    text(474.374, 204.287, "Model", bold=True)
    marker(481.206, 216.68, "o", markerfacecolor=style.NEUTRAL)
    text(494.523, 221.233, MODEL_LABELS["sana"])
    marker(585.4, 216.68, "s", markerfacecolor="white")
    text(598.719, 221.233, MODEL_LABELS["nitro"])


def draw(path: Path) -> Path:
    """Draw Figure 3 to ``path``."""
    with style.figure(WIDTH, HEIGHT, style.wide_rc()) as fig:
        # (a) Reconstruction and utilization.
        axis = _panel(fig, 47.521, 191.733, "(a) Reconstruction and utilization")
        _scatter(axis, reconstruction_points(), 20.0, 0.78, 0.75)
        axis.set_xlim(0.735, 1.013)
        axis.set_ylim(-4.0, 106.0)
        axis.set_xticks([0.75, 0.85, 0.95, 1.0], [".75", ".85", ".95", "1.0"])
        axis.set_yticks([0, 50, 100])
        axis.set_xlabel("EV (raw space)")
        axis.set_ylabel("Utilization (%)")

        # (b) Utilization and visual evidence.
        axis = _panel(fig, 269.023, 413.235, "(b) Utilization and visual evidence")
        _scatter(axis, evidence_points(), 20.0, 0.78, 0.75)
        axis.set_xlim(-4.0, 106.0)
        axis.set_ylim(-4.0, 106.0)
        axis.set_xticks([0, 50, 100])
        axis.set_yticks([0, 50, 100])
        axis.set_xlabel("Utilization (%)")
        axis.set_ylabel("Coverage (%)")

        # (c) Utilization gains from centering.
        axis = _panel(fig, 490.526, 630.412, "(c) Utilization gains from centering")
        axis.axhline(0.0, color=style.ZERO_LINE, linewidth=0.85, zorder=1.2)
        gains = centering_gains()
        _scatter(axis, [Point(g.model, g.family, g.x, g.gain) for g in gains], 22.0, 0.8, 0.8)
        for (family, centering), median in centering_medians().items():
            center = CENTERINGS.index(centering) + FAMILY_OFFSET[family]
            axis.hlines(
                median,
                center - MEDIAN_HALF_WIDTH,
                center + MEDIAN_HALF_WIDTH,
                color=style.FAMILY_COLORS[family],
                linewidth=2.6,
                zorder=5,
            )
        axis.set_xlim(-0.48, 1.48)
        axis.set_ylim(-4.0, 86.0)
        axis.set_xticks([0, 1], ["Mean", "Geo. median"])
        axis.set_yticks([0, 40, 80])
        axis.set_ylabel("Utilization gain (pp)")

        # (d) Median coverage heatmap.
        axis = style.axes_pt(fig, 707.702, 41.577, 851.915, 155.627)
        medians = median_coverage()
        grid = np.array([[medians[(n, f)] for f in FAMILIES] for n in INPUTS])
        axis.imshow(grid, cmap=HEATMAP_COLORS, aspect="auto", interpolation="nearest", extent=(-0.5, 2.5, 4.5, -0.5))
        for boundary in (0.5, 1.5):
            axis.axvline(boundary, color="white", linewidth=1.1, zorder=2)
        for boundary in (0.5, 1.5, 2.5, 3.5):
            axis.axhline(boundary, color="white", linewidth=1.1, zorder=2)
        for spine in axis.spines.values():
            spine.set_visible(True)
            spine.set_color("white")
            spine.set_linewidth(1.1)
        top = top_cells()
        for row, normalization in enumerate(INPUTS):
            for column, family in enumerate(FAMILIES):
                highlighted = (normalization, family) in top
                axis.text(
                    column,
                    row + CELL_BASELINE,
                    f"{medians[(normalization, family)]:.0f}",
                    ha="center",
                    va="baseline",
                    fontsize=style.WIDE_LABEL,
                    color="white" if highlighted else HEATMAP_TEXT,
                    weight="bold" if highlighted else "normal",
                )
        rows = sorted(INPUTS.index(n) for n, _ in top)
        columns = sorted(FAMILIES.index(f) for _, f in top)
        axis.add_patch(
            Rectangle(
                (columns[0] - 0.5, rows[0] - 0.5),
                columns[-1] - columns[0] + 1,
                rows[-1] - rows[0] + 1,
                fill=False,
                edgecolor=style.FAMILY_COLORS["topk"],
                linewidth=1.8,
                zorder=1.5,
            )
        )
        axis.set_xticks(range(len(FAMILIES)), [style.FAMILY_SHORT[f] for f in FAMILIES], fontsize=12.45)
        axis.set_yticks(range(len(INPUTS)), [HEATMAP_ROWS[n] for n in INPUTS])
        axis.tick_params(axis="x", length=0, pad=4.69, color=style.TICK, labelcolor=style.TICK)
        axis.tick_params(axis="y", length=0, pad=5.14, color=style.TICK, labelcolor=style.TICK)
        axis.set_title("(d) Median coverage (%)", fontsize=style.WIDE_LABEL, weight="bold", pad=12.0)

        _legend(fig)
        return style.save_pdf(fig, path)


def render(out_dir: Path) -> list[Path]:
    """Write ``fig3_sae_training/training_recipe.pdf`` under ``out_dir``."""
    return [draw(out_dir / OUTPUT)]
