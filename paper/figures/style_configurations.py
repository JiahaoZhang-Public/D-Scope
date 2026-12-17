"""Figure 9: style-suppression trade-offs across the 30 layer-14 dictionaries.

Reconstruction. The paper's figure was drawn by a later revision of the
``configuration_metrics`` plot of the style-appendix script (same layout,
restyled); that revision was not retained. This module redraws it from
``style_unit_metrics.csv`` with the geometry and style measured in the
paper PDF: UA, IRA and CRA (%) with 95% bootstrap intervals for every
dictionary, the preservation-constrained selection shaded, and the 90%
retention reference dashed.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from paper import style
from paper.datasets import FAMILIES, INPUTS, MODEL_LABELS, MODELS, StyleUnit, style_selection, style_unit
from paper.marks import Mark

OUTPUT = Path("app_fig_style") / "style_configurations.pdf"
WIDTH, HEIGHT = 396.0, 439.2
METRICS = (("ua", "UA (%)"), ("ira", "IRA (%)"), ("cra", "CRA (%)"))
COLUMNS = ((89.893, 177.383), (196.63, 284.12), (303.367, 390.857))
ROWS = {"sana": (43.476, 182.404), "nitro": (236.586, 375.515)}
HEADERS = {"sana": 20.04, "nitro": 213.149}
INPUT_LABELS = {
    "none": "None",
    "mean_center_mean": "Mean",
    "mean_center_geometric_median": "Geo.",
    "layernorm_sqrt_d": "LN",
    "rms": "RMS",
}
SHADE = "#E4E9ED"
SEPARATOR = "#D9DDDF"
REFERENCE = "#858B91"
SELECTED_EDGE = "#36393B"
RETENTION = 90.0


def rows() -> list[tuple[str, str, float]]:
    """(family, input setting, y position) of the 15 dictionaries; families are separated by half a row."""
    positions = []
    for family_index, family in enumerate(FAMILIES):
        for input_index, normalization in enumerate(INPUTS):
            positions.append((family, normalization, family_index * 5.5 + input_index))
    return positions


def interval(unit: StyleUnit, metric: str) -> tuple[float, float, float]:
    """(point estimate, lower, upper) of ``metric`` in percent."""
    value = getattr(unit, metric)
    low, high = getattr(unit, f"{metric}_ci")
    return 100.0 * value, 100.0 * low, 100.0 * high


def marks() -> list[Mark]:
    """Every point estimate and 95% interval, in percent; dictionaries at their row positions."""
    result = []
    for model in MODELS:
        for metric, _ in METRICS:
            panel = f"{model}/{metric}"
            for family, normalization, y in rows():
                value, low, high = interval(style_unit(model, family, normalization), metric)
                result.append(Mark(panel, f"{family}/point", value, y))
                result.append(Mark(panel, f"{family}/interval", low, y, high, y))
    return result


def _panel(fig: Any, model: str, column: int, metric: str, title: str) -> None:
    left, right = COLUMNS[column]
    top, bottom = ROWS[model]
    axis = style.axes_pt(fig, left, top, right, bottom)
    axis.set_facecolor(style.PANEL_LIGHT)
    axis.grid(axis="x", color=style.GRID_LIGHT, linewidth=0.5, alpha=0.85, linestyle=(0, (3.0, 3.0)))
    axis.tick_params(axis="x", length=2.5, width=0.6, color=style.TICK, labelcolor=style.TICK, pad=2.5)
    axis.tick_params(axis="y", length=0, pad=3.2, color=style.TICK, labelcolor=style.TICK, labelsize=8.02)
    selected = style_selection(model)
    layout = rows()
    selected_y = next(y for f, n, y in layout if (f, n) == (selected.family, selected.normalization))
    axis.axhspan(selected_y - 0.46, selected_y + 0.46, color=SHADE, linewidth=0, zorder=0.6)
    for boundary in (4.75, 10.25):
        axis.axhline(boundary, color=SEPARATOR, linewidth=0.5, zorder=1)
    if metric != "ua":
        axis.axvline(RETENTION, color=REFERENCE, linewidth=0.8, linestyle=(0, (4.0, 3.0)), zorder=2)
    for family, normalization, y in layout:
        unit = style_unit(model, family, normalization)
        value, low, high = interval(unit, metric)
        chosen = unit == selected
        axis.errorbar(
            value,
            y,
            xerr=[[value - low], [high - value]],
            fmt=style.FAMILY_MARKERS[family],
            color=style.FAMILY_COLORS[family],
            markersize=3.8 if chosen else 3.4,
            markeredgecolor=SELECTED_EDGE if chosen else "white",
            markeredgewidth=0.85 if chosen else 0.3,
            elinewidth=0.85 if chosen else 0.65,
            capsize=1.2,
            zorder=3,
        )
    axis.set_xlim(-4.0, 104.0)
    axis.set_ylim(15.6, -0.6)
    axis.set_xticks([0, 50, 100])
    axis.set_yticks([y for _, _, y in layout])
    if column == 0:
        labels = [f"{style.FAMILY_LABELS[f]} · {INPUT_LABELS[n]}" for f, n, _ in layout]
        axis.set_yticklabels(labels)
        for tick, (family, normalization, _) in zip(axis.get_yticklabels(), layout, strict=True):
            if (family, normalization) == (selected.family, selected.normalization):
                tick.set_fontweight("bold")
    else:
        axis.set_yticklabels([])
    axis.set_title(title, fontsize=style.TEXT_LABEL, pad=5.0)


def draw(path: Path) -> Path:
    """Draw Figure 9 to ``path``."""
    rc = style.text_rc(**{"axes.edgecolor": style.SPINE_LIGHT, "axes.linewidth": 0.65})
    with style.figure(WIDTH, HEIGHT, rc) as fig:
        for letter, model in zip("ab", MODELS, strict=True):
            style.text_pt(
                fig,
                WIDTH / 2,
                HEADERS[model],
                f"({letter}) {MODEL_LABELS[model]}",
                ha="center",
                va="baseline",
                fontsize=9.96,
                weight="bold",
            )
            for column, (metric, title) in enumerate(METRICS):
                _panel(fig, model, column, metric, title)
        for x, label_x, family in zip((135.731, 199.578, 245.955), (145.18, 209.025, 255.402), FAMILIES, strict=True):
            color = style.FAMILY_COLORS[family]
            fig.lines.append(
                Line2D(
                    [x / WIDTH],
                    [1.0 - 402.392 / HEIGHT],
                    transform=fig.transFigure,
                    marker=style.FAMILY_MARKERS[family],
                    markersize=4.3,
                    color=color,
                    markeredgewidth=1.0,
                    linestyle="none",
                )
            )
            style.text_pt(fig, label_x, 405.542, style.FAMILY_LABELS[family], va="baseline", fontsize=style.TEXT_LABEL)
        fig.patches.append(
            Rectangle(
                (112.361 / WIDTH, 1.0 - 425.176 / HEIGHT),
                12.75 / WIDTH,
                5.95 / HEIGHT,
                transform=fig.transFigure,
                facecolor=SHADE,
                linewidth=0,
            )
        )
        style.text_pt(fig, 129.36, 425.176, "Selected configuration", va="baseline", fontsize=8.47)
        fig.lines.append(
            Line2D(
                [216.665 / WIDTH, 229.415 / WIDTH],
                [1.0 - 422.201 / HEIGHT] * 2,
                transform=fig.transFigure,
                color=REFERENCE,
                linewidth=0.8,
                linestyle=(0, (4.0, 3.0)),
            )
        )
        style.text_pt(fig, 233.662, 425.176, "90% retention reference", va="baseline", fontsize=8.47)
        return style.save_pdf(fig, path)


def render(out_dir: Path) -> list[Path]:
    """Write ``app_fig_style/style_configurations.pdf`` under ``out_dir``."""
    return [draw(out_dir / OUTPUT)]
