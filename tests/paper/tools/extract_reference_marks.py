"""Extract the plotted values of the paper figures into test fixtures.

Maintenance tool, not run by the test suite. It reads the vector content of the
figure PDFs of the paper (the ``figs/`` folder of the paper sources), converts
every marker, bar and summary line back to data coordinates using the axis
tick marks, labels each mark by panel and series from its colour and shape,
and writes ``tests/paper/fixtures/reference/<figure>_marks.csv`` with columns
``panel,series,x,y,x2,y2`` (``x2``/``y2`` only for segments and bars).

Requires PyMuPDF (``pip install pymupdf``)::

    python tests/paper/tools/extract_reference_marks.py PATH/TO/figs
"""

from __future__ import annotations

import argparse
import csv
from collections.abc import Callable
from pathlib import Path
from typing import Any

import fitz  # PyMuPDF

OUT = Path(__file__).resolve().parents[1] / "fixtures" / "reference"
TICK = "#44484B"
BACKGROUNDS = {"#F7F7F7", "#F8F8F8"}
FAMILY_BY_COLOR = {"#6B7FA3": "vanilla_l1", "#D9844F": "topk", "#D9844E": "topk", "#5FA89D": "jumprelu"}

Row = tuple[str, str, float, float, float | None, float | None]


def hexcolor(color: Any) -> str:
    if not color:
        return ""
    return "#{:02X}{:02X}{:02X}".format(*(round(c * 255) for c in color[:3]))


class Figure:
    """Drawings, text and axes of one single-page figure PDF."""

    def __init__(self, path: Path, tick_color: str = TICK) -> None:
        page = fitz.open(path)[0]
        self.drawings = page.get_drawings()
        self.spans = [
            (span["text"].strip(), fitz.Rect(span["bbox"]), line["dir"])
            for block in page.get_text("dict")["blocks"]
            for line in block.get("lines", [])
            for span in line["spans"]
            if span["text"].strip()
        ]
        self.tick_color = tick_color
        self.axes = [
            d["rect"]
            for d in self.drawings
            if hexcolor(d.get("fill")) in BACKGROUNDS and d["items"][0][0] == "re" and len(d["items"]) == 1
        ]

    def ticks(self, box: fitz.Rect, axis: str) -> list[float]:
        """Tick positions (points) along one axis of ``box``."""
        found = set()
        for d in self.drawings:
            if hexcolor(d.get("color")) != self.tick_color or len(d["items"]) != 1 or d["items"][0][0] != "l":
                continue
            r = d["rect"]
            if (
                axis == "x"
                and abs(r.x0 - r.x1) < 1e-3
                and abs(r.y0 - box.y1) < 0.05
                and box.x0 - 1 <= r.x0 <= box.x1 + 1
            ):
                found.add(round(r.x0, 4))
            if (
                axis == "y"
                and abs(r.y0 - r.y1) < 1e-3
                and abs(r.x1 - box.x0) < 0.05
                and box.y0 - 1 <= r.y0 <= box.y1 + 1
            ):
                found.add(round(r.y0, 4))
        return sorted(found)

    def linear(self, box: fitz.Rect, axis: str, values: list[float]) -> Callable[[float], float]:
        """Map points to data along ``axis`` from its ticks, whose data values are ``values``."""
        ticks = self.ticks(box, axis)
        if axis == "y":
            ticks = ticks[::-1]  # PDF y grows downward; list values bottom-up
        if len(ticks) != len(values):
            raise ValueError(f"{axis} ticks {ticks} do not match values {values}")
        (p0, v0), (p1, v1) = (ticks[0], values[0]), (ticks[-1], values[-1])
        scale = (v1 - v0) / (p1 - p0)
        for p, v in zip(ticks, values, strict=True):
            if abs(v0 + (p - p0) * scale - v) > 1e-3 * max(1.0, abs(v1 - v0)):
                raise ValueError(f"non-linear {axis} axis: {ticks} -> {values}")
        return lambda p: v0 + (p - p0) * scale

    def inside(self, box: fitz.Rect, margin: float = 3.0) -> list[dict[str, Any]]:
        out = []
        for d in self.drawings:
            r = d["rect"]
            cx, cy = (r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2
            if box.x0 - margin <= cx <= box.x1 + margin and box.y0 - margin <= cy <= box.y1 + margin:
                out.append(d)
        return out


def kind(d: dict[str, Any]) -> str:
    items = "".join(i[0] for i in d["items"])
    r = d["rect"]
    small = r.width < 12 and r.height < 12
    if items in ("cccccccc", "cccc") and small:
        return "circle"
    if items == "re" and small:
        return "square"
    if items == "lll" and small:
        return "triangle"
    if items == "llllllllll":
        return "star"
    if items == "l":
        return "line"
    return items


def center(d: dict[str, Any]) -> tuple[float, float]:
    """Marker anchor; a five-point star's anchor lies 1 / (1 + cos 36 deg) of its height below its top."""
    r = d["rect"]
    if kind(d) == "star":
        return (r.x0 + r.x1) / 2, r.y0 + (r.y1 - r.y0) / 1.809017
    return (r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2


def endpoints(d: dict[str, Any]) -> tuple[float, float, float, float]:
    _, p0, p1 = d["items"][0]
    return p0.x, p0.y, p1.x, p1.y


def write(name: str, rows: list[Row]) -> None:
    path = OUT / f"{name}_marks.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["panel", "series", "x", "y", "x2", "y2"])
        for panel, series, x, y, x2, y2 in rows:
            writer.writerow(
                [
                    panel,
                    series,
                    f"{x:.6g}",
                    f"{y:.6g}",
                    "" if x2 is None else f"{x2:.6g}",
                    "" if y2 is None else f"{y2:.6g}",
                ]
            )
    print(f"{path.name}: {len(rows)} marks")


def family_of(d: dict[str, Any]) -> str:
    color = hexcolor(d.get("fill")) if hexcolor(d.get("fill")) in FAMILY_BY_COLOR else hexcolor(d.get("color"))
    return FAMILY_BY_COLOR[color]


# ---------------------------------------------------------------------------


def fig3(figs: Path) -> None:
    fig = Figure(figs / "fig3_sae_training" / "training_recipe.pdf")
    boxes = sorted(fig.axes, key=lambda r: r.x0)
    specs = (
        ("a", [0.75, 0.85, 0.95, 1.0], [0, 50, 100]),
        ("b", [0, 50, 100], [0, 50, 100]),
        ("c", [0, 1], [0, 40, 80]),
    )
    rows: list[Row] = []
    for box, (panel, xs, ys) in zip(boxes, specs, strict=True):
        fx, fy = fig.linear(box, "x", xs), fig.linear(box, "y", ys)
        for d in fig.inside(box):
            shape = kind(d)
            if shape in ("circle", "square"):
                model = "sana" if shape == "circle" else "nitro"
                x, y = center(d)
                rows.append((panel, f"{model}/{family_of(d)}", fx(x), fy(y), None, None))
            elif shape == "line" and (d.get("width") or 0) > 2:
                x0, y0, x1, _ = endpoints(d)
                rows.append(("c_median", family_of(d), fx((x0 + x1) / 2), fy(y0), None, None))
    # (d) heatmap: displayed cell values and the outlined cells.
    heat = [s for s in fig.spans if s[1].x0 > 700 and 40 < s[1].y0 < 155 and s[0].isdigit()]
    columns = ("vanilla_l1", "topk", "jumprelu")
    rows_d = ("none", "mean_center_mean", "mean_center_geometric_median", "layernorm_sqrt_d", "rms")
    for text, rect, _ in heat:
        column = int((rect.x0 + rect.x1) / 2 - 707.702) // 48
        row = int((rect.y0 + rect.y1) / 2 - 41.577) // 23
        rows.append(("d", f"{rows_d[row]}/{columns[column]}", float(column), float(text), None, None))
    for d in fig.drawings:
        r = d["rect"]
        if kind(d) == "re" and r.x0 > 700 and hexcolor(d.get("color")) in FAMILY_BY_COLOR:
            rows.append(("d_outline", "cells", (r.x0 - 707.702) / 48.07, (r.y0 - 41.577) / 22.81, None, None))
            rows.append(("d_outline", "cells", (r.x1 - 707.702) / 48.07, (r.y1 - 41.577) / 22.81, None, None))
    write("fig3", rows)


def fig4(figs: Path) -> None:
    envs = {"circle": "sana_student_default", "square": "nitro_student_default", "triangle": "sana_teacher_default"}
    fig = Figure(figs / "fig4_benchmarking" / "panels" / "panel_b_target_gain.pdf")
    (box,) = fig.axes
    fx, fy = fig.linear(box, "x", [0.8, 0.9, 1.0, 1.1, 1.2]), fig.linear(box, "y", [40, 60, 80, 100])
    rows: list[Row] = []
    for d in fig.inside(box):
        shape = kind(d)
        x, y = center(d)
        if shape in envs:
            alpha = d.get("fill_opacity") if shape != "square" else d.get("stroke_opacity")
            retrieval = "direct" if alpha is not None and alpha < 0.5 else "contrastive"
            rows.append(("b", f"{envs[shape]}/{family_of(d)}/{retrieval}", fx(x), fy(y), None, None))
        elif shape == "star":
            rows.append(("b", "dense", fx(x), fy(y), None, None))
        elif shape == "line" and hexcolor(d.get("color")) == "#9A9A9A":
            x0, y0, x1, y1 = endpoints(d)
            rows.append(("b_pair", "line", fx(x0), fy(y0), fx(x1), fy(y1)))
    fig = Figure(figs / "fig4_benchmarking" / "panels" / "panel_c_centering.pdf")
    (box,) = fig.axes
    fx, fy = fig.linear(box, "x", [0, 1]), fig.linear(box, "y", [-2, 0, 2, 4, 6])
    for d in fig.inside(box):
        shape = kind(d)
        x, y = center(d)
        if shape in envs:
            alpha = d.get("fill_opacity") if shape != "square" else d.get("stroke_opacity")
            retrieval = "direct" if alpha is not None and alpha < 0.5 else "contrastive"
            rows.append(("c", f"{envs[shape]}/{family_of(d)}/{retrieval}", fx(x), fy(y), None, None))
        elif shape == "line" and (d.get("width") or 0) > 2:
            x0, y0, x1, _ = endpoints(d)
            rows.append(("c_median", family_of(d), fx((x0 + x1) / 2), fy(y0), None, None))
    write("fig4", rows)


def fig5(figs: Path) -> None:
    fig = Figure(figs / "app_sae_training" / "app_sae_sparsity_evidence_violin.pdf")
    boxes = sorted(fig.axes, key=lambda r: (r.y0, r.x0))
    rows: list[Row] = []
    for box, model in zip(boxes[:2], ("sana", "nitro"), strict=True):
        fx, fy = fig.linear(box, "x", [0, 1, 2]), fig.linear(box, "y", [50, 100, 150, 200])
        for d in fig.inside(box, margin=0):
            shape = kind(d)
            if shape == "circle":
                x, y = center(d)
                series = "median" if hexcolor(d.get("fill")) == "#FFFFFF" else "point"
                family = FAMILY_BY_COLOR[hexcolor(d.get("color") if series == "median" else d.get("fill"))]
                rows.append((f"sparsity/{model}", f"{family}/{series}", fx(x), fy(y), None, None))
            elif shape == "line" and hexcolor(d.get("color")) in FAMILY_BY_COLOR:
                x0, y0, x1, y1 = endpoints(d)
                series = "iqr" if (d.get("width") or 0) > 2 else "range"
                low, high = sorted((fy(y0), fy(y1)))
                rows.append((f"sparsity/{model}", f"{family_of(d)}/{series}", fx(x0), low, fx(x1), high))
    for box, model in zip(boxes[2:], ("sana", "nitro"), strict=True):
        fx, fy = fig.linear(box, "x", [0, 50, 100]), fig.linear(box, "y", [0.15, 0.2, 0.25, 0.3, 0.35])
        for d in fig.inside(box, margin=0):
            if kind(d) == "circle":
                x, y = center(d)
                rows.append((f"evidence/{model}", family_of(d), fx(x), fy(y), None, None))
    write("fig5", rows)


def fig6(figs: Path) -> None:
    fig = Figure(figs / "app_sae_training" / "app_sae_depth_distributions.pdf")
    boxes = sorted(fig.axes, key=lambda r: (r.y0, r.x0))
    metrics = (("ev", [0.75, 0.85, 0.95, 1.0]), ("utilization", [0, 50, 100]), ("coverage", [0, 50, 100]))
    rows: list[Row] = []
    for index, box in enumerate(boxes):
        metric, ys = metrics[index // 2]
        model = ("sana", "nitro")[index % 2]
        panel = f"{metric}/{model}"
        fx, fy = fig.linear(box, "x", [0, 1, 2, 3, 4]), fig.linear(box, "y", ys)
        for d in fig.inside(box, margin=0):
            shape = kind(d)
            items = "".join(i[0] for i in d["items"])
            if shape == "circle":
                x, y = center(d)
                rows.append((panel, f"{family_of(d)}/dot", fx(x), fy(y), None, None))
            elif items == "qu":
                r = d["rect"]
                rows.append((panel, f"{family_of(d)}/box", fx(r.x0), fy(r.y1), fx(r.x1), fy(r.y0)))
            elif shape == "line" and hexcolor(d.get("color")) in FAMILY_BY_COLOR:
                x0, y0, x1, y1 = endpoints(d)
                width = d.get("width") or 0
                if width > 1.0:
                    rows.append((panel, f"{family_of(d)}/median", fx(x0), fy(y0), fx(x1), fy(y1)))
                elif abs(x0 - x1) < 1e-3:
                    low, high = sorted((fy(y0), fy(y1)))
                    rows.append((panel, f"{family_of(d)}/whisker", fx(x0), low, fx(x1), high))
    write("fig6", rows)


def fig7(figs: Path) -> None:
    fig = Figure(figs / "app_fig_benchmark" / "concept_category_source_context.pdf")
    boxes = sorted(fig.axes, key=lambda r: (r.y0, r.x0))
    columns = ("sana_student_default", "sana_teacher_default", "nitro_student_default")
    rows_ = ("under-specified", "explicit-conflict")
    rows: list[Row] = []
    for index, box in enumerate(boxes):
        panel = f"{rows_[index // 3]}/{columns[index % 3]}"
        fx = fig.linear(box, "x", [0, 20, 40, 60])

        def fy(p: float, box: fitz.Rect = box) -> float:
            return (p - box.y0) / ((box.y1 - box.y0) / 5.1) - 0.55

        for d in fig.inside(box, margin=0):
            shape = kind(d)
            x, y = center(d)
            if shape == "square":
                rows.append((panel, f"{family_of(d)}/direct", fx(x), fy(y), None, None))
            elif shape == "circle":
                rows.append((panel, f"{family_of(d)}/contrastive", fx(x), fy(y), None, None))
            elif shape == "line" and not d.get("fill") and (d.get("stroke_opacity") or 1) > 0.9:
                x0, y0, x1, y1 = endpoints(d)
                if abs(y0 - y1) < 1e-3 and hexcolor(d.get("color")) in FAMILY_BY_COLOR:
                    rows.append((panel, f"{family_of(d)}/errorbar", fx(x0), fy(y0), fx(x1), fy(y1)))
    write("fig7", rows)


def fig8a(figs: Path) -> None:
    fig = Figure(figs / "fig5_broader_uses" / "panel_a_style_suppression.pdf", tick_color="#111111")
    (box,) = fig.axes
    fx = fig.linear(box, "x", [0, 50, 100])
    colors = {"#6B7FA3": "sana", "#D9844E": "nitro"}
    bars: list[tuple[str, float, float, float]] = []
    for d in fig.inside(box, margin=0):
        r = d["rect"]
        fill = hexcolor(d.get("fill"))
        if "".join(i[0] for i in d["items"]) == "re" and fill in colors:
            bars.append((f"{colors[fill]}/bar", (r.y0 + r.y1) / 2, fx(r.x0), fx(r.x1)))
        elif kind(d) == "line" and hexcolor(d.get("color")) == "#202020":
            x0, y0, x1, y1 = endpoints(d)
            if abs(y0 - y1) < 1e-3:
                bars.append(("errorbar", y0, fx(x0), fx(x1)))
    # Bars and error bars are identified by their top-to-bottom rank within the series.
    rows: list[Row] = []
    for series in sorted({b[0] for b in bars}):
        group = sorted((b for b in bars if b[0] == series), key=lambda b: b[1])
        rows.extend(("a", series, low, float(rank), high, None) for rank, (_, _, low, high) in enumerate(group))
    write("fig8a", rows)


def fig9(figs: Path) -> None:
    fig = Figure(figs / "app_fig_style" / "style_configurations.pdf")
    boxes = sorted(fig.axes, key=lambda r: (r.y0, r.x0))
    metrics = ("ua", "ira", "cra")
    rows: list[Row] = []
    for index, box in enumerate(boxes):
        panel = f"{('sana', 'nitro')[index // 3]}/{metrics[index % 3]}"
        fx = fig.linear(box, "x", [0, 50, 100])

        def fy(p: float, box: fitz.Rect = box) -> float:
            return (p - box.y0) / ((box.y1 - box.y0) / 16.2) - 0.6

        for d in fig.inside(box, margin=0):
            shape = kind(d)
            x, y = center(d)
            if shape in ("circle", "square", "triangle"):
                rows.append((panel, f"{family_of(d)}/point", fx(x), fy(y), None, None))
            elif shape == "line" and not d.get("fill") and hexcolor(d.get("color")) in FAMILY_BY_COLOR:
                x0, y0, x1, y1 = endpoints(d)
                if abs(y0 - y1) < 1e-3:
                    rows.append((panel, f"{family_of(d)}/interval", fx(x0), fy(y0), fx(x1), fy(y1)))
    write("fig9", rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("figs", type=Path, help="figs/ folder of the paper sources")
    args = parser.parse_args()
    for extract in (fig3, fig4, fig5, fig6, fig7, fig8a, fig9):
        extract(args.figs)


if __name__ == "__main__":
    main()
