"""Figure 8 (a): style suppression of the two preservation-qualified dictionaries.

Port of the panel-(a) function of the paper's Fig. 8 renderer, reading
``style_representatives.csv``. Bars show target suppression (UA), retained
styles (IRA), object accuracy (CRA) and mismatch-control UA of the selected
SANA-Sprint and Nitro-1-PixArt dictionaries, with 95% bootstrap intervals for
the targeted metrics.

Panels (b)-(d) are not rendered: (b) plots per-image readout scores against
human labels in the separate readout dataset, and (c, d) show generated images.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from matplotlib.figure import Figure
from matplotlib.patches import Patch

from paper import style
from paper.datasets import style_representatives
from paper.marks import Mark

OUTPUT = Path("fig5_broader_uses") / "panel_a_style_suppression.pdf"
TEXT_WIDTH_MM = 139.7
PANEL_WIDTH_MM = 0.215 * TEXT_WIDTH_MM
PANEL_HEIGHT_MM = 54.0
COLORS = {"sana": "#6B7FA3", "nitro": "#D9844E"}
METRICS = ("ua", "ira", "cra", "mismatched_ua")
INK = "#111111"

RC: dict[str, Any] = {
    "font.family": "serif",
    "font.serif": ["Nimbus Roman", "Times New Roman", "Times", "Liberation Serif", "DejaVu Serif"],
    "font.size": 7.5,
    "axes.titlesize": 8,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5,
    "axes.linewidth": 0.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.pad": 2,
    "ytick.major.pad": 2,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
}


def bars() -> dict[str, list[tuple[float, float | None, float | None]]]:
    """Per generator: (value, CI low, CI high) in percent for UA, IRA, CRA and mismatch UA."""
    result = {}
    for model, row in style_representatives().items():
        values: list[tuple[float, float | None, float | None]] = []
        for metric in METRICS:
            value = 100.0 * float(row[metric])
            if metric == "mismatched_ua":
                values.append((value, None, None))
            else:
                values.append((value, 100.0 * float(row[f"{metric}_ci_low"]), 100.0 * float(row[f"{metric}_ci_high"])))
        result[model] = values
    return result


def marks() -> list[Mark]:
    """Bars and bootstrap intervals; ``y`` is the top-to-bottom rank within the series."""
    result = []
    intervals: list[tuple[float, float, float]] = []
    for model in ("sana", "nitro"):
        offset = 0.18 if model == "sana" else -0.18
        for rank, (value, low, high) in enumerate(bars()[model]):
            result.append(Mark("a", f"{model}/bar", 0.0, float(rank), value))
            if low is not None and high is not None:
                intervals.append((3 - rank + offset, low, high))
    for rank, (_, low, high) in enumerate(sorted(intervals, reverse=True)):
        result.append(Mark("a", "errorbar", low, float(rank), high))
    return result


def _axes_mm(fig: Figure, box: tuple[float, float, float, float]) -> Any:
    x, y, width, height = box
    total_width, total_height = fig.get_size_inches() * 25.4
    return fig.add_axes((x / total_width, 1 - (y + height) / total_height, width / total_width, height / total_height))


def draw(path: Path) -> Path:
    """Draw Figure 8 (a) to ``path``."""
    x, y, width, height = 0.0, 0.0, PANEL_WIDTH_MM, PANEL_HEIGHT_MM
    with style.figure(width / 25.4 * 72.0, height / 25.4 * 72.0, RC) as fig:
        axis = _axes_mm(fig, (x + 15.5, y + 7.5, width - 17.4, height - 16.5))
        axis.set_facecolor("#F7F7F7")
        for model, offset in (("sana", 0.18), ("nitro", -0.18)):
            for index, (value, low, high) in enumerate(bars()[model]):
                position = 3 - index + offset
                axis.barh(position, value, height=0.30, color=COLORS[model], zorder=2)
                if low is not None and high is not None:
                    axis.errorbar(
                        value,
                        position,
                        xerr=[[value - low], [high - value]],
                        fmt="none",
                        color="#202020",
                        elinewidth=0.45,
                        capsize=1.2,
                        capthick=0.45,
                        zorder=3,
                    )
        axis.set(
            xlim=(0, 105),
            ylim=(-0.55, 3.55),
            xticks=(0, 50, 100),
            yticks=(3, 2, 1, 0),
            yticklabels=("Target\nsuppression", "Retained\nstyles", "Object\naccuracy", "Mismatch\ncontrol"),
            xlabel="Score (%)",
        )
        axis.tick_params(axis="y", length=0, pad=2)
        axis.tick_params(axis="x", length=2, pad=2)
        axis.xaxis.labelpad = 2
        figure_width, figure_height = fig.get_size_inches() * 25.4
        fig.legend(
            handles=[
                Patch(color=COLORS[model], label=label) for model, label in (("sana", "SANA"), ("nitro", "Nitro"))
            ],
            loc="center",
            bbox_to_anchor=((x + width / 2) / figure_width, 1 - (y + 4.5) / figure_height),
            ncol=2,
            frameon=False,
            fontsize=7.5,
            handlelength=0.8,
            handletextpad=0.3,
            columnspacing=0.7,
            borderaxespad=0,
            borderpad=0,
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, format="pdf", dpi=450, metadata={"Creator": "D-Scope paper renderer", "CreationDate": None})
        return path


def render(out_dir: Path) -> list[Path]:
    """Write ``fig5_broader_uses/panel_a_style_suppression.pdf`` under ``out_dir``."""
    return [draw(out_dir / OUTPUT)]
