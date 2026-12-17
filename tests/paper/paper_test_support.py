"""Helpers for comparing rendered paper items with the paper."""

from __future__ import annotations

import csv
import re
from collections import defaultdict
from pathlib import Path

from paper.marks import Mark

# Rendered file -> page size (points) of the paper's figure.
PAGE_SIZES = {
    "fig3_sae_training/training_recipe.pdf": (864.0, 237.6),
    "fig4_benchmarking/panels/panel_b_target_gain.pdf": (349.92, 180.248),
    "fig4_benchmarking/panels/panel_c_centering.pdf": (349.92, 120.165),
    "fig4_benchmarking/panels/legend.pdf": (864.0, 34.21),
    "app_sae_training/app_sae_sparsity_evidence_violin.pdf": (396.0, 309.6),
    "app_sae_training/app_sae_depth_distributions.pdf": (396.0, 406.8),
    "app_fig_benchmark/concept_category_source_context.pdf": (396.0, 363.6),
    "fig5_broader_uses/panel_a_style_suppression.pdf": (85.14, 153.071),
    "app_fig_style/style_configurations.pdf": (396.0, 439.2),
}

NUMBER = re.compile(r"N/A|-?\d[\d,]*(?:\.\d+)?")
_TOKEN = re.compile(r"[^\s{}\\$()]+")
_ROW_END = re.compile(r"\\\\\*?")
_COMMENT = re.compile(r"(?<!\\)%.*")


def table_rows(tex: str) -> list[list[str]]:
    """Data rows of a LaTeX table as lists of whitespace-normalized cells.

    Rows are taken after the column header: after ``\\endlastfoot`` for a
    longtable, otherwise after the first ``\\midrule``. Rule, spacing and
    end-of-environment commands are ignored.
    """
    text = "\n".join(_COMMENT.sub("", line) for line in tex.splitlines())
    if r"\endlastfoot" in text:
        body = text.split(r"\endlastfoot", 1)[1]
    else:
        body = re.split(r"(?<!c)\\midrule", text, maxsplit=1)[1]
    rows = []
    for chunk in _ROW_END.split(body):
        chunk = re.sub(r"\\(addlinespace(\[[^]]*\])?|midrule|bottomrule|toprule)", " ", chunk)
        chunk = re.sub(r"\\end\{[^}]*\}.*", " ", chunk, flags=re.S)
        if "&" not in chunk:
            continue
        rows.append([" ".join(cell.split()) for cell in chunk.split("&")])
    return rows


def numbers(rows: list[list[str]]) -> list[str]:
    """Every number (and N/A) that stands alone in a cell of the given rows, in order.

    Cells are split at whitespace, braces, parentheses, ``$`` and backslashes, so
    ``\\SteeringResult{\\mathbf{31.1}}{0.5}`` yields ``31.1`` and ``0.5`` while
    labels such as ``L1`` yield nothing.
    """
    return [token for row in rows for cell in row for token in _TOKEN.findall(cell) if NUMBER.fullmatch(token)]


def cell_differences(rendered: str, expected: str) -> list[tuple[int, int, str, str]]:
    """``(row, column, paper cell, rendered cell)`` for every cell that differs."""
    ours, theirs = table_rows(rendered), table_rows(expected)
    if len(ours) != len(theirs):
        raise AssertionError(f"{len(ours)} rendered rows but {len(theirs)} rows in the paper")
    differences = []
    for index, (mine, reference) in enumerate(zip(ours, theirs, strict=True)):
        if len(mine) != len(reference):
            raise AssertionError(f"row {index}: {len(mine)} rendered cells but {len(reference)} in the paper")
        differences += [
            (index, column, b, a) for column, (a, b) in enumerate(zip(mine, reference, strict=True)) if a != b
        ]
    return differences


def load_marks(path: Path) -> list[Mark]:
    """Marks of a fixture CSV (``panel,series,x,y,x2,y2``)."""
    with path.open(newline="", encoding="utf-8") as handle:
        return [
            Mark(
                row["panel"],
                row["series"],
                float(row["x"]),
                float(row["y"]),
                float(row["x2"]) if row["x2"] else None,
                float(row["y2"]) if row["y2"] else None,
            )
            for row in csv.DictReader(handle)
        ]


def _coordinates(mark: Mark) -> list[float]:
    values = [mark.x, mark.y]
    if mark.x2 is not None:
        values.append(mark.x2)
    if mark.y2 is not None:
        values.append(mark.y2)
    return values


def mark_mismatches(expected: list[Mark], reference: list[Mark], relative: float = 2e-4) -> list[str]:
    """Differences between two sets of marks, matched within each (panel, series).

    Marks are matched greedily to the nearest mark of the paper. A coordinate
    matches when it lies within ``relative`` times the panel's span in that
    coordinate.
    """
    groups: dict[tuple[str, str], tuple[list[Mark], list[Mark]]] = defaultdict(lambda: ([], []))
    for mark in expected:
        groups[(mark.panel, mark.series)][0].append(mark)
    for mark in reference:
        groups[(mark.panel, mark.series)][1].append(mark)
    spans: dict[str, list[float]] = {}
    for panel in {key[0] for key in groups}:
        values = [_coordinates(m) for key, (a, b) in groups.items() if key[0] == panel for m in a + b]
        width = max(len(v) for v in values)
        spans[panel] = [
            max(max(v[i] for v in values if len(v) > i) - min(v[i] for v in values if len(v) > i), 1e-9)
            for i in range(width)
        ]
    problems = []
    for key, (ours, theirs) in sorted(groups.items()):
        if len(ours) != len(theirs):
            problems.append(f"{key}: {len(ours)} rendered marks, {len(theirs)} in the paper")
            continue
        remaining = list(theirs)
        for mark in ours:
            here = _coordinates(mark)
            scale = spans[key[0]][: len(here)]
            candidates = [
                (max(abs(a - b) / s for a, b, s in zip(here, _coordinates(o), scale, strict=True)), j)
                for j, o in enumerate(remaining)
                if len(_coordinates(o)) == len(here)
            ]
            if not candidates:
                problems.append(f"{key}: no mark in the paper for {mark}")
                continue
            distance, index = min(candidates)
            if distance > relative:
                problems.append(f"{key}: {mark} is {distance:.2e} of the span from {remaining[index]}")
            remaining.pop(index)
    return problems
