"""Figure 4 (b), (c) and legend: single-feature steering across generators and dictionaries.

Reconstruction. The script that drew the paper's panels was not retained;
this module redraws them from ``steering_per_seed_metrics.csv`` with the
geometry, style and data transformations measured in the paper's PDFs.
Panel (a) shows generated images and is not rendered here.

As in the paper, both panels start from the values displayed in Table 1
(seed means x 1,000, rounded to one decimal):

- (b) every dictionary and retrieval strategy at
  ``x = LPIPS-out / LPIPS-out(Oracle Dense)`` and
  ``y = 100 * delta / delta(Oracle Dense)``, with direct and contrastive
  retrieval of the same dictionary connected;
- (c) the target-gain change from mean or geometric-median centering relative
  to the matched uncentered dictionary, ``delta(centered) - delta(None)``,
  rounded to one decimal, with one horizontal bar per family at the median of
  its six (environment x retrieval) changes.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from paper import style
from paper.datasets import ENVIRONMENTS, FAMILIES, INPUTS, RETRIEVALS, MethodKey, steering_summary
from paper.marks import Mark

OUTPUTS = {
    "b": Path("fig4_benchmarking") / "panels" / "panel_b_target_gain.pdf",
    "c": Path("fig4_benchmarking") / "panels" / "panel_c_centering.pdf",
    "legend": Path("fig4_benchmarking") / "panels" / "legend.pdf",
}
ENVIRONMENT_MARKERS = {"sana_student_default": "o", "nitro_student_default": "s", "sana_teacher_default": "^"}
ENVIRONMENT_LABELS = {
    "sana_student_default": "SANA-Sprint",
    "nitro_student_default": "Nitro-1-PixArt",
    "sana_teacher_default": "SANA (teacher)",
}
CENTERINGS = ("mean_center_mean", "mean_center_geometric_median")
CENTERING_LABELS = {"mean_center_mean": "Mean", "mean_center_geometric_median": "Geo. median"}
RETRIEVAL_ALPHA = {"direct": 0.35, "contrastive": 1.0}

# Panel (c) horizontal layout, in category units.
FAMILY_OFFSET = {"vanilla_l1": -0.26, "topk": 0.0, "jumprelu": 0.26}
RETRIEVAL_OFFSET = {"direct": -0.02, "contrastive": 0.02}
ENVIRONMENT_OFFSET = {"sana_student_default": -0.07, "nitro_student_default": 0.0, "sana_teacher_default": 0.07}
MEDIAN_HALF_WIDTH = 0.08

MARKER_AREA = 20.0
STAR_AREA = 90.0


def display_values() -> dict[MethodKey, tuple[float, float]]:
    """(Region SigLIP delta, LPIPS-out) x 1,000 rounded to one decimal, as displayed in Table 1."""
    return {
        key: (float(f"{1000.0 * s.region_delta_mean:.1f}"), float(f"{1000.0 * s.lpips_out_mean:.1f}"))
        for key, s in steering_summary("all", "all").items()
    }


@dataclass(frozen=True)
class TradeoffPoint:
    """One dictionary and retrieval strategy in panel (b)."""

    environment: str
    family: str
    normalization: str
    retrieval: str
    delta: float
    lpips: float
    dense_delta: float
    dense_lpips: float

    @property
    def x(self) -> float:
        """LPIPS-out relative to Oracle Dense."""
        return self.lpips / self.dense_lpips

    @property
    def y(self) -> float:
        """Target gain in percent of Oracle Dense."""
        return 100.0 * self.delta / self.dense_delta


def tradeoff_points() -> list[TradeoffPoint]:
    """The 90 points of panel (b): 3 environments x 15 dictionaries x 2 retrievals."""
    values = display_values()
    points = []
    for environment in ENVIRONMENTS:
        dense_delta, dense_lpips = values[(environment, "dense", "shared", "shared")]
        for family in FAMILIES:
            for normalization in INPUTS:
                for retrieval in RETRIEVALS:
                    delta, lpips = values[(environment, family, normalization, retrieval)]
                    points.append(
                        TradeoffPoint(
                            environment, family, normalization, retrieval, delta, lpips, dense_delta, dense_lpips
                        )
                    )
    return points


@dataclass(frozen=True)
class CenteringGain:
    """Change in displayed target gain from centering, for one matched comparison in panel (c)."""

    family: str
    centering: str
    environment: str
    retrieval: str
    delta_centered: float
    delta_none: float

    @property
    def gain(self) -> float:
        """``delta(centered) - delta(None)``, rounded to one decimal."""
        return round(self.delta_centered - self.delta_none, 1)

    @property
    def x(self) -> float:
        """Horizontal position: centering category plus family, retrieval and environment offsets."""
        return (
            CENTERINGS.index(self.centering)
            + FAMILY_OFFSET[self.family]
            + RETRIEVAL_OFFSET[self.retrieval]
            + ENVIRONMENT_OFFSET[self.environment]
        )


def centering_gains() -> list[CenteringGain]:
    """The 36 matched comparisons of panel (c): 2 centerings x 3 families x 3 environments x 2 retrievals."""
    values = display_values()
    return [
        CenteringGain(
            family,
            centering,
            environment,
            retrieval,
            values[(environment, family, centering, retrieval)][0],
            values[(environment, family, "none", retrieval)][0],
        )
        for centering in CENTERINGS
        for retrieval in RETRIEVALS
        for family in FAMILIES
        for environment in ENVIRONMENTS
    ]


def centering_medians() -> dict[tuple[str, str], float]:
    """Median centering gain per (family, centering) over its six comparisons."""
    gains = centering_gains()
    return {
        (family, centering): statistics.median(g.gain for g in gains if (g.family, g.centering) == (family, centering))
        for family in FAMILIES
        for centering in CENTERINGS
    }


def marks() -> list[Mark]:
    """Every plotted value of panels (b) and (c), including the direct-contrastive pairs of (b)."""
    points = tradeoff_points()
    by_key = {(p.environment, p.family, p.normalization, p.retrieval): p for p in points}
    result = [Mark("b", f"{p.environment}/{p.family}/{p.retrieval}", p.x, p.y) for p in points]
    result.append(Mark("b", "dense", 1.0, 100.0))
    for environment in ENVIRONMENTS:
        for family in FAMILIES:
            for normalization in INPUTS:
                direct = by_key[(environment, family, normalization, "direct")]
                contrastive = by_key[(environment, family, normalization, "contrastive")]
                result.append(Mark("b_pair", "line", direct.x, direct.y, contrastive.x, contrastive.y))
    result += [Mark("c", f"{g.environment}/{g.family}/{g.retrieval}", g.x, g.gain) for g in centering_gains()]
    result += [
        Mark("c_median", family, CENTERINGS.index(centering) + FAMILY_OFFSET[family], median)
        for (family, centering), median in centering_medians().items()
    ]
    return result


def _axes_style(axis: Any) -> None:
    axis.set_facecolor(style.PANEL)
    style.dashed_grid(axis, style.GRID, 0.65, 0.65, (4.0, 3.0))
    axis.tick_params(length=3.0, width=0.7, color=style.TICK, labelcolor=style.TICK)


def _marker(
    axis: Any, x: list[float], y: list[float], environment: str, family: str, alpha: float, ring: float
) -> None:
    color = style.FAMILY_COLORS[family]
    marker = ENVIRONMENT_MARKERS[environment]
    if marker == "s":
        axis.scatter(x, y, s=MARKER_AREA, marker="s", facecolors="none", edgecolors=color, linewidths=ring, alpha=alpha)
    else:
        axis.scatter(x, y, s=MARKER_AREA, marker=marker, c=color, edgecolors="white", linewidths=0.3, alpha=alpha)


def draw_tradeoff(path: Path) -> Path:
    """Panel (b): target gain versus outside-region change, both relative to Oracle Dense."""
    points = tradeoff_points()
    with style.figure(349.92, 180.248, style.wide_rc()) as fig:
        axis = style.axes_pt(fig, 63.703, 2.16, 347.76, 129.324)
        _axes_style(axis)
        axis.axvline(1.0, color=style.REFERENCE, linewidth=0.8, linestyle="--", zorder=1)
        axis.axhline(100.0, color=style.REFERENCE, linewidth=0.8, alpha=0.6, linestyle=(0, (1.0, 1.6)), zorder=1)
        by_key = {(p.environment, p.family, p.normalization, p.retrieval): p for p in points}
        for environment in ENVIRONMENTS:
            for family in FAMILIES:
                for normalization in INPUTS:
                    direct = by_key[(environment, family, normalization, "direct")]
                    contrastive = by_key[(environment, family, normalization, "contrastive")]
                    axis.plot(
                        [direct.x, contrastive.x],
                        [direct.y, contrastive.y],
                        color="#9A9A9A",
                        alpha=0.3,
                        linewidth=0.4,
                        zorder=1.5,
                    )
        for retrieval in RETRIEVALS:
            for environment in ENVIRONMENTS:
                for family in FAMILIES:
                    group = [by_key[(environment, family, n, retrieval)] for n in INPUTS]
                    _marker(
                        axis,
                        [p.x for p in group],
                        [p.y for p in group],
                        environment,
                        family,
                        RETRIEVAL_ALPHA[retrieval],
                        0.75,
                    )
        axis.scatter([1.0], [100.0], s=STAR_AREA, marker="*", c="black", linewidths=0, zorder=4)
        axis.set_xlim(0.76, 1.23)
        axis.set_ylim(35.0, 104.0)
        axis.set_xticks([0.8, 0.9, 1.0, 1.1, 1.2], [".8", ".9", "1.0", "1.1", "1.2"])
        axis.set_yticks([40, 60, 80, 100])
        axis.set_ylabel("Target gain\n(% of Oracle Dense)", labelpad=2.65, linespacing=1.155)
        axis.set_xlabel("LPIPS-out (× Oracle Dense)", labelpad=17.75)
        axis.text(
            0.5,
            -0.2355,
            "← more local  less local →",
            transform=axis.transAxes,
            ha="center",
            va="center",
            fontsize=11.2,
            color=style.REFERENCE,
        )
        return style.save_pdf(fig, path)


def draw_centering(path: Path) -> Path:
    """Panel (c): change in target gain from centering, with family medians."""
    gains = centering_gains()
    medians = centering_medians()
    with style.figure(349.92, 120.165, style.wide_rc()) as fig:
        axis = style.axes_pt(fig, 63.703, 4.501, 347.76, 100.485)
        _axes_style(axis)
        axis.axhline(0.0, color=style.ZERO_LINE, linewidth=0.85, zorder=1.2)
        for retrieval in RETRIEVALS:
            for environment in ENVIRONMENTS:
                for centering in CENTERINGS:
                    for family in FAMILIES:
                        (point,) = [
                            g
                            for g in gains
                            if (g.retrieval, g.environment, g.centering, g.family)
                            == (retrieval, environment, centering, family)
                        ]
                        _marker(axis, [point.x], [point.gain], environment, family, RETRIEVAL_ALPHA[retrieval], 0.8)
        for (family, centering), median in medians.items():
            center = CENTERINGS.index(centering) + FAMILY_OFFSET[family]
            axis.hlines(
                median,
                center - MEDIAN_HALF_WIDTH,
                center + MEDIAN_HALF_WIDTH,
                color=style.FAMILY_COLORS[family],
                linewidth=2.6,
                zorder=5,
            )
        axis.set_xlim(-0.5, 1.5)
        axis.set_ylim(-3.5, 6.2)
        axis.set_xticks([0, 1], [CENTERING_LABELS[c] for c in CENTERINGS])
        axis.set_yticks([-2, 0, 2, 4, 6])
        axis.set_ylabel("$\\Delta_{\\mathrm{target}}$ gain\n($\\times 10^3$)", labelpad=3.55, linespacing=1.25)
        return style.save_pdf(fig, path)


def draw_legend(path: Path) -> Path:
    """The legend shared by panels (b) and (c), placed below the figure."""
    rc = style.wide_rc()
    with style.figure(864.0, 34.21, rc) as fig:
        width, height = 864.0, 34.21

        def text(x: float, baseline: float, label: str, bold: bool = False) -> None:
            style.text_pt(
                fig, x, baseline, label, ha="left", va="baseline", fontsize=12.95, weight="bold" if bold else "normal"
            )

        def patch(x0: float, x1: float, color: str) -> None:
            fig.patches.append(
                Rectangle(
                    (x0 / width, 1.0 - 11.225 / height),
                    (x1 - x0) / width,
                    (11.225 - 2.16) / height,
                    transform=fig.transFigure,
                    facecolor=color,
                    linewidth=0,
                )
            )

        def marker(x: float, y: float, symbol: str, size: float, **kwargs: Any) -> None:
            fig.lines.append(
                Line2D(
                    [x / width],
                    [1.0 - y / height],
                    transform=fig.transFigure,
                    marker=symbol,
                    markersize=size,
                    linestyle="none",
                    **kwargs,
                )
            )

        # Marker centres and text baselines, in points from the top-left corner.
        row1, row2 = 6.69, 24.64
        titles1, entries1, titles2, entries2 = 11.132, 11.225, 28.992, 29.17
        text(77.022, titles1, "SAE family", bold=True)
        for (x0, x1, label_x), family in zip(
            ((146.562, 160.16, 166.635), (234.023, 247.62, 254.095), (296.498, 310.096, 316.571)), FAMILIES, strict=True
        ):
            patch(x0, x1, style.FAMILY_COLORS[family])
            text(label_x, entries1, style.FAMILY_LABELS[family])
        text(406.5, 11.047, "Model", bold=True)
        marker(474.739, row1, "o", 5.8, color=style.NEUTRAL, markeredgewidth=1.0)
        text(488.013, entries1, ENVIRONMENT_LABELS["sana_student_default"])
        marker(579.277, row1, "s", 5.8, markerfacecolor="none", markeredgecolor=style.NEUTRAL, markeredgewidth=1.0)
        text(592.551, entries1, ENVIRONMENT_LABELS["nitro_student_default"])
        marker(689.565, row1, "^", 5.8, color=style.NEUTRAL, markeredgewidth=1.0)
        text(702.839, entries1, ENVIRONMENT_LABELS["sana_teacher_default"])
        text(77.022, titles2, "Retrieval", bold=True)
        marker(153.361, row2, "o", 6.8, color=style.NEUTRAL, alpha=0.35, markeredgewidth=0)
        text(166.635, entries2, "Direct")
        marker(218.853, row2, "o", 6.8, color=style.NEUTRAL, markeredgewidth=0)
        text(232.126, entries2, "Contrastive")
        text(406.5, titles2, "Reference", bold=True)
        marker(474.739, row2, "*", 9.487, color="black", markeredgewidth=0)
        text(488.013, entries2, "Oracle Dense")
        return style.save_pdf(fig, path)


def render(out_dir: Path) -> list[Path]:
    """Write panels (b), (c) and the legend under ``out_dir/fig4_benchmarking/panels``."""
    return [
        draw_tradeoff(out_dir / OUTPUTS["b"]),
        draw_centering(out_dir / OUTPUTS["c"]),
        draw_legend(out_dir / OUTPUTS["legend"]),
    ]
