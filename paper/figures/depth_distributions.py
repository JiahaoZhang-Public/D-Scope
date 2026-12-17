"""Figure 6: dictionary quality across transformer layers.

Reconstruction. The script that drew the paper's figure was not retained;
this module redraws it from ``dictionary_metrics.csv`` with the geometry and
style measured in the paper PDF. Columns are generators; rows are SAE
input-space EV, dictionary utilization (%) and evidence coverage (%). Each box
summarizes the five input settings of one layer and family: interquartile
range (linear-interpolated quartiles), median line, whiskers to the observed
range, and one dot per input setting.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.patches import Rectangle

from paper import style
from paper.datasets import FAMILIES, LAYERS, MODEL_LABELS, MODELS, DictionaryUnit, dictionary_units
from paper.marks import Mark

OUTPUT = Path("app_sae_training") / "app_sae_depth_distributions.pdf"
WIDTH, HEIGHT = 396.0, 406.8
COLUMNS = {"sana": (45.541, 190.299), "nitro": (245.307, 390.065)}
ROWS = ((28.471, 105.821), (154.552, 231.902), (280.634, 357.984))
FAMILY_OFFSET = {"vanilla_l1": -0.245, "topk": 0.0, "jumprelu": 0.245}
BOX_WIDTH = 0.18
CAP_WIDTH = 0.09


@dataclass(frozen=True)
class Metric:
    """One row of the figure."""

    key: str
    title: str
    label: str
    value: Callable[[DictionaryUnit], float]
    limits: tuple[float, float]
    ticks: tuple[float, ...]
    tick_labels: tuple[str, ...]


METRICS = (
    Metric(
        "ev",
        "EV",
        "EV (input space)",
        lambda u: u.ev_input,
        (0.72, 1.015),
        (0.75, 0.85, 0.95, 1.00),
        ("0.75", "0.85", "0.95", "1.00"),
    ),
    Metric(
        "utilization",
        "utilization",
        "Utilization (%)",
        lambda u: 100.0 * u.utilization,
        (-3.0, 104.0),
        (0, 50, 100),
        ("0", "50", "100"),
    ),
    Metric(
        "coverage",
        "coverage",
        "Coverage (%)",
        lambda u: 100.0 * u.coverage,
        (-3.0, 104.0),
        (0, 50, 100),
        ("0", "50", "100"),
    ),
)


@dataclass(frozen=True)
class BoxSummary:
    """Box statistics of the five input settings of one generator, layer and family."""

    values: tuple[float, ...]
    q1: float
    median: float
    q3: float
    low: float
    high: float


def box_summary(metric: Metric, model: str, layer: int, family: str) -> BoxSummary:
    """Summary of ``metric`` over the five input settings."""
    values = tuple(
        sorted(metric.value(u) for u in dictionary_units() if (u.model, u.layer, u.family) == (model, layer, family))
    )
    if len(values) != 5:
        raise ValueError(f"expected five input settings for {(model, layer, family)}")
    q1, median, q3 = (float(v) for v in np.percentile(values, [25, 50, 75]))
    return BoxSummary(values, q1, median, q3, min(values), max(values))


def marks() -> list[Mark]:
    """Every dot, box, median line and whisker, in category units (layers at 0-4)."""
    result = []
    for metric in METRICS:
        for model in MODELS:
            panel = f"{metric.key}/{model}"
            for index, layer in enumerate(LAYERS):
                for family in FAMILIES:
                    summary = box_summary(metric, model, layer, family)
                    x = index + FAMILY_OFFSET[family]
                    left, right = x - BOX_WIDTH / 2, x + BOX_WIDTH / 2
                    result += [Mark(panel, f"{family}/dot", x, value) for value in summary.values]
                    result += [
                        Mark(panel, f"{family}/box", left, summary.q1, right, summary.q3),
                        Mark(panel, f"{family}/median", left, summary.median, right, summary.median),
                        Mark(panel, f"{family}/whisker", x, summary.low, x, summary.q1),
                        Mark(panel, f"{family}/whisker", x, summary.q3, x, summary.high),
                    ]
    return result


def _box(axis: Any, position: float, summary: BoxSummary, color: str) -> None:
    left = position - BOX_WIDTH / 2
    axis.add_patch(
        Rectangle((left, summary.q1), BOX_WIDTH, summary.q3 - summary.q1, facecolor=color, alpha=0.2, linewidth=0)
    )
    axis.add_patch(
        Rectangle(
            (left, summary.q1),
            BOX_WIDTH,
            summary.q3 - summary.q1,
            fill=False,
            edgecolor=color,
            linewidth=0.65,
            joinstyle="miter",
            zorder=2.1,
        )
    )
    axis.plot([left, left + BOX_WIDTH], [summary.median, summary.median], color=color, linewidth=1.05, zorder=2.2)
    for end, extreme in ((summary.q1, summary.low), (summary.q3, summary.high)):
        axis.plot([position, position], [end, extreme], color=color, linewidth=0.6, zorder=2.0)
        axis.plot(
            [position - CAP_WIDTH / 2, position + CAP_WIDTH / 2],
            [extreme, extreme],
            color=color,
            linewidth=0.6,
            zorder=2,
        )
    axis.scatter(
        [position] * len(summary.values),
        summary.values,
        s=3.8,
        c=color,
        edgecolors="white",
        linewidths=0.15,
        zorder=4,
    )


def draw(path: Path) -> Path:
    """Draw Figure 6 to ``path``."""
    rc = style.text_rc(**{"axes.edgecolor": style.SPINE_LIGHT, "axes.linewidth": 0.65})
    letters = iter("abcdef")
    with style.figure(WIDTH, HEIGHT, rc) as fig:
        for row, metric in enumerate(METRICS):
            for model in MODELS:
                left, right = COLUMNS[model]
                top, bottom = ROWS[row]
                axis = style.axes_pt(fig, left, top, right, bottom)
                axis.set_facecolor(style.PANEL_LIGHT)
                style.dashed_grid(axis, style.GRID_LIGHT, 0.5, 0.85, (3.0, 3.0))
                axis.tick_params(length=2.5, width=0.6, color=style.TICK, labelcolor=style.TICK)
                axis.tick_params(axis="x", pad=2.5)
                axis.tick_params(axis="y", pad=2.54)
                for index, layer in enumerate(LAYERS):
                    for family in FAMILIES:
                        _box(
                            axis,
                            index + FAMILY_OFFSET[family],
                            box_summary(metric, model, layer, family),
                            style.FAMILY_COLORS[family],
                        )
                axis.set_xlim(-0.55, len(LAYERS) - 0.45)
                axis.set_ylim(*metric.limits)
                axis.set_xticks(range(len(LAYERS)), [str(layer) for layer in LAYERS])
                axis.set_yticks(metric.ticks, metric.tick_labels)
                axis.set_ylabel(metric.label, labelpad=2.85)
                if row == len(METRICS) - 1:
                    axis.set_xlabel("Layer", labelpad=2.71)
                axis.set_title(
                    f"({next(letters)}) {MODEL_LABELS[model]}: {metric.title}",
                    fontsize=style.TEXT_LABEL,
                    weight="bold",
                    pad=7.0,
                )
        for (x0, label_x), family in zip(
            ((129.161, 145.359), (195.707, 211.905), (244.785, 260.982)), FAMILIES, strict=True
        ):
            color = style.FAMILY_COLORS[family]
            fig.patches.append(
                Rectangle(
                    (x0 / WIDTH, 1.0 - 393.929 / HEIGHT),
                    11.7 / WIDTH,
                    6.3 / HEIGHT,
                    transform=fig.transFigure,
                    facecolor=(*_rgb(color), 0.35),
                    edgecolor=color,
                    linewidth=0.7,
                )
            )
            style.text_pt(fig, label_x, 393.93, style.FAMILY_LABELS[family], va="baseline", fontsize=style.TEXT_LABEL)
        return style.save_pdf(fig, path)


def _rgb(color: str) -> tuple[float, float, float]:
    value = color.lstrip("#")
    red, green, blue = (int(value[i : i + 2], 16) / 255.0 for i in (0, 2, 4))
    return red, green, blue


def render(out_dir: Path) -> list[Path]:
    """Write ``app_sae_training/app_sae_depth_distributions.pdf`` under ``out_dir``."""
    return [draw(out_dir / OUTPUT)]
