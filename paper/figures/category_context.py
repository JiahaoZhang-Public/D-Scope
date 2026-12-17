"""Figure 7: target alignment by concept category and source context.

Reconstruction. The script that drew the paper's figure was not retained;
this module redraws it from ``steering_per_seed_metrics.csv`` with the
geometry and style measured in the paper PDF. Columns are generation
environments, rows are source contexts. For every SAE family, category and
retrieval strategy, the five input settings are averaged within each
generation seed; points show the mean and error bars the sample SD over the
three seed averages, multiplied by 1,000.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from paper import style
from paper.datasets import DIFFICULTIES, FAMILIES, INPUTS, RETRIEVALS, steering_seeds
from paper.marks import Mark

OUTPUT = Path("app_fig_benchmark") / "concept_category_source_context.pdf"
WIDTH, HEIGHT = 396.0, 363.6
COLUMNS = (
    ("sana_student_default", "SANA-Sprint", (72.073, 167.517)),
    ("sana_teacher_default", "SANA (teacher)", (183.743, 279.187)),
    ("nitro_student_default", "Nitro-1-PixArt", (295.413, 390.857)),
)
ROWS = (
    ("under-specified", "Under-specified", (42.537, 142.042)),
    ("explicit-conflict", "Explicit-conflict", (184.829, 284.334)),
)
CATEGORIES = (
    ("color", "Color"),
    ("texture", "Texture /\npattern"),
    ("appearance", "Local\nappearance"),
    ("material", "Material"),
    ("state", "Local state /\ngeometry"),
)
FAMILY_OFFSET = {"vanilla_l1": -0.225, "topk": 0.0, "jumprelu": 0.225}


@dataclass(frozen=True)
class CategoryPoint:
    """Mean and sample SD (x 1,000) of one environment, context, category, family and retrieval."""

    environment: str
    difficulty: str
    topic: str
    family: str
    retrieval: str
    seed_means: tuple[float, ...]

    @property
    def mean(self) -> float:
        """Mean over seeds of the input-setting average, x 1,000."""
        return 1000.0 * statistics.fmean(self.seed_means)

    @property
    def sd(self) -> float:
        """Sample SD over seeds, x 1,000."""
        return 1000.0 * statistics.stdev(self.seed_means)


def category_points() -> list[CategoryPoint]:
    """The 180 plotted points: 3 environments x 2 contexts x 5 categories x 3 families x 2 retrievals."""
    per_seed: dict[tuple[str, str, str, str, str, int], list[float]] = {}
    for row in steering_seeds():
        if row.family in FAMILIES and row.difficulty in DIFFICULTIES and row.topic != "all":
            key = (row.environment, row.difficulty, row.topic, row.family, row.retrieval, row.seed)
            per_seed.setdefault(key, []).append(row.region_delta)
    points = []
    for environment, _, _ in COLUMNS:
        for difficulty, _, _ in ROWS:
            for topic, _ in CATEGORIES:
                for family in FAMILIES:
                    for retrieval in RETRIEVALS:
                        means = []
                        for seed in (0, 1, 2):
                            values = per_seed[(environment, difficulty, topic, family, retrieval, seed)]
                            if len(values) != len(INPUTS):
                                raise ValueError("expected one value per input setting")
                            means.append(statistics.fmean(values))
                        points.append(CategoryPoint(environment, difficulty, topic, family, retrieval, tuple(means)))
    return points


def marks() -> list[Mark]:
    """Every point and SD bar; categories at rows 0-4 (top to bottom) with family offsets."""
    result = []
    for point in category_points():
        panel = f"{point.difficulty}/{point.environment}"
        topic_row = [topic for topic, _ in CATEGORIES].index(point.topic)
        y = topic_row + FAMILY_OFFSET[point.family]
        result.append(Mark(panel, f"{point.family}/{point.retrieval}", point.mean, y))
        result.append(Mark(panel, f"{point.family}/errorbar", point.mean - point.sd, y, point.mean + point.sd, y))
    return result


def _panel(fig: Any, box: tuple[float, float, float, float], title: str, labels: bool) -> Any:
    axis = style.axes_pt(fig, *box)
    axis.set_facecolor(style.PANEL_LIGHT)
    axis.grid(axis="x", color=style.GRID_LIGHT, linewidth=0.5, alpha=0.85, linestyle=(0, (3.0, 3.0)))
    axis.tick_params(axis="x", length=2.5, width=0.6, color=style.TICK, labelcolor=style.TICK, pad=2.5)
    axis.tick_params(axis="y", length=0, pad=4.1, color=style.TICK, labelcolor=style.TICK)
    axis.set_xlim(-3.0, 72.0)
    axis.set_ylim(len(CATEGORIES) - 0.45, -0.55)
    axis.set_xticks([0, 20, 40, 60])
    axis.set_yticks(range(len(CATEGORIES)), [label for _, label in CATEGORIES] if labels else [])
    for tick in axis.get_yticklabels():
        tick.set_multialignment("right")
    axis.set_title(title, fontsize=8.57, pad=6.0)
    return axis


def draw(path: Path) -> Path:
    """Draw Figure 7 to ``path``."""
    points = {(p.environment, p.difficulty, p.topic, p.family, p.retrieval): p for p in category_points()}
    rc = style.text_rc(**{"axes.edgecolor": style.SPINE_LIGHT, "axes.linewidth": 0.65})
    letters = iter("abcdef")
    with style.figure(WIDTH, HEIGHT, rc) as fig:
        for row_index, (difficulty, row_label, (top, bottom)) in enumerate(ROWS):
            for column_index, (environment, column_label, (left, right)) in enumerate(COLUMNS):
                axis = _panel(fig, (left, top, right, bottom), f"({next(letters)}) {row_label}", column_index == 0)
                if row_index == 0:
                    style.text_pt(
                        fig,
                        (left + right) / 2,
                        17.45,
                        column_label,
                        ha="center",
                        va="baseline",
                        weight="bold",
                        fontsize=style.TEXT_LABEL,
                    )
                for category_index, (topic, _) in enumerate(CATEGORIES):
                    for family in FAMILIES:
                        y = category_index + FAMILY_OFFSET[family]
                        color = style.FAMILY_COLORS[family]
                        direct = points[(environment, difficulty, topic, family, "direct")]
                        contrastive = points[(environment, difficulty, topic, family, "contrastive")]
                        axis.plot([direct.mean, contrastive.mean], [y, y], color=color, alpha=0.55, linewidth=0.75)
                        for point, marker, face, size in (
                            (direct, "s", "white", 3.1),
                            (contrastive, "o", color, 3.25),
                        ):
                            axis.errorbar(
                                point.mean,
                                y,
                                xerr=point.sd,
                                fmt=marker,
                                markersize=size,
                                markerfacecolor=face,
                                markeredgecolor=color,
                                markeredgewidth=0.65,
                                ecolor=color,
                                elinewidth=0.65,
                                capsize=1.05,
                                capthick=0.65,
                                zorder=3,
                            )
        style.text_pt(
            fig,
            229.68,
            310.97,
            "Target gain $\\Delta_{\\mathrm{target}}$ ($\\times 10^3$)",
            ha="center",
            va="baseline",
            fontsize=style.TEXT_LABEL,
        )
        for (x0, label_x), family in zip(
            ((130.781, 145.18), (194.628, 209.025), (241.005, 255.402)), FAMILIES, strict=True
        ):
            fig.patches.append(
                Rectangle(
                    (x0 / WIDTH, 1.0 - 331.509 / HEIGHT),
                    9.9 / WIDTH,
                    6.301 / HEIGHT,
                    transform=fig.transFigure,
                    facecolor=style.FAMILY_COLORS[family],
                    linewidth=0,
                )
            )
            style.text_pt(fig, label_x, 331.509, style.FAMILY_LABELS[family], va="baseline", fontsize=style.TEXT_LABEL)
        for x, symbol, face, edge_width, label_x, label in (
            (164.478, "s", "white", 0.7, 173.926, "Direct"),
            (217.569, "o", style.NEUTRAL, 1.0, 227.016, "Contrastive"),
        ):
            fig.lines.append(
                Line2D(
                    [x / WIDTH],
                    [1.0 - 345.812 / HEIGHT],
                    transform=fig.transFigure,
                    marker=symbol,
                    markersize=4.0,
                    markerfacecolor=face,
                    markeredgecolor=style.NEUTRAL,
                    markeredgewidth=edge_width,
                    linestyle="none",
                )
            )
            style.text_pt(fig, label_x, 348.962, label, va="baseline", fontsize=style.TEXT_LABEL)
        return style.save_pdf(fig, path)


def render(out_dir: Path) -> list[Path]:
    """Write ``app_fig_benchmark/concept_category_source_context.pdf`` under ``out_dir``."""
    return [draw(out_dir / OUTPUT)]
