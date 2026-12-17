"""Render the paper's steering benchmark table (Tab. 1, ``tab:steering-main``) from the seed summary.

Input is the method summary written by ``dscope bench summarize-seeds``
(``method_summary.csv``, or the rows of
``dscope.bench.summary.summarize_over_seeds``). Each cell is the mean
+- sample SD over the three generation-seed means of the ``all`` difficulty and
``all`` topic stratum, both multiplied by 1,000 and printed with one decimal.
Rows are No intervention, Oracle Prompt (``prompt_rewrite``), Oracle Dense
(``dense``) and the 15 SAE dictionaries (family x input normalization);
columns are model environment x retrieval strategy x metric (Region SigLIP
Delta, LPIPS-out). The baselines do not depend on the retrieval strategy and
repeat in both column groups. **Bold** marks the better retrieval strategy
within each dictionary, model and metric (higher Delta, lower LPIPS-out),
compared on unrounded means; exact ties are not bold.

The layout is ``configs/paper/steering_benchmark/tables.yaml`` (the same as
:data:`DEFAULT_LAYOUT`).
"""

from __future__ import annotations

import csv
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

__all__ = [
    "DEFAULT_LAYOUT",
    "SteeringCell",
    "SteeringRow",
    "TableLayout",
    "format_value",
    "load_layout",
    "read_method_summary",
    "render_latex",
    "render_markdown",
    "steering_main_rows",
]

DEFAULT_LAYOUT: dict[str, Any] = {
    "difficulty_group": "all",
    "topic_group": "all",
    "scale": 1000,
    "decimals": 1,
    "environments": [
        {"id": "sana_student_default", "label": "SANA Student"},
        {"id": "nitro_student_default", "label": "Nitro Student"},
        {"id": "sana_teacher_default", "label": "SANA Teacher"},
    ],
    "retrievals": [
        {"id": "direct", "label": "Direct"},
        {"id": "contrastive", "label": "Contrastive"},
    ],
    "metrics": [
        {"id": "region_delta", "label": r"$\Delta\uparrow$", "higher_is_better": True},
        {"id": "lpips_out", "label": r"LPIPS$\downarrow$", "higher_is_better": False},
    ],
    "baselines": [
        {"method_group": "no_intervention", "label": "No intervention"},
        {"method_group": "prompt_rewrite", "label": "Oracle Prompt"},
        {"method_group": "dense", "label": "Oracle Dense"},
    ],
    "families": [
        {"id": "vanilla_l1", "label": "L1"},
        {"id": "topk", "label": "TopK"},
        {"id": "jumprelu", "label": "JumpReLU"},
    ],
    "normalizations": [
        {"id": "none", "label": "None"},
        {"id": "mean_center_mean", "label": "Mean center"},
        {"id": "mean_center_geometric_median", "label": "Geo. center"},
        {"id": "layernorm_sqrt_d", "label": "LayerNorm"},
        {"id": "rms", "label": "RMS"},
    ],
}

_FLOAT_FIELDS = ("region_delta_mean", "region_delta_std", "lpips_out_mean", "lpips_out_std")
_SHARED = "shared"


@dataclass(frozen=True)
class TableLayout:
    """Rows, columns and number format of Tab. 1."""

    difficulty_group: str
    topic_group: str
    scale: float
    decimals: int
    environments: tuple[tuple[str, str], ...]
    retrievals: tuple[tuple[str, str], ...]
    metrics: tuple[tuple[str, str, bool], ...]
    baselines: tuple[tuple[str, str], ...]
    families: tuple[tuple[str, str], ...]
    normalizations: tuple[tuple[str, str], ...]

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> TableLayout:
        """Build a layout from the ``tables.yaml`` mapping."""
        return cls(
            difficulty_group=str(raw["difficulty_group"]),
            topic_group=str(raw["topic_group"]),
            scale=float(raw["scale"]),
            decimals=int(raw["decimals"]),
            environments=tuple((str(item["id"]), str(item["label"])) for item in raw["environments"]),
            retrievals=tuple((str(item["id"]), str(item["label"])) for item in raw["retrievals"]),
            metrics=tuple(
                (str(item["id"]), str(item["label"]), bool(item["higher_is_better"])) for item in raw["metrics"]
            ),
            baselines=tuple((str(item["method_group"]), str(item["label"])) for item in raw["baselines"]),
            families=tuple((str(item["id"]), str(item["label"])) for item in raw["families"]),
            normalizations=tuple((str(item["id"]), str(item["label"])) for item in raw["normalizations"]),
        )


@dataclass(frozen=True)
class SteeringCell:
    """One mean +- SD cell (unscaled values)."""

    environment: str
    retrieval: str
    metric: str
    mean: float
    std: float
    bold: bool


@dataclass(frozen=True)
class SteeringRow:
    """One table row: a baseline (``family`` is its method group, ``normalization`` ``shared``) or an SAE."""

    label: str
    input_label: str
    family: str
    normalization: str
    cells: tuple[SteeringCell, ...]


def load_layout(path: str | Path | None = None) -> TableLayout:
    """Read a ``tables.yaml`` layout (its ``steering_main`` entry), or return :data:`DEFAULT_LAYOUT`."""
    if path is None:
        return TableLayout.from_mapping(DEFAULT_LAYOUT)
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping) or not isinstance(raw.get("steering_main"), Mapping):
        raise ValueError(f"{path} has no 'steering_main' table layout")
    return TableLayout.from_mapping(raw["steering_main"])


def read_method_summary(path: str | Path) -> list[dict[str, Any]]:
    """Read ``method_summary.csv``; the mean and SD columns become floats."""
    with Path(path).open(newline="", encoding="utf-8") as handle:
        rows = [dict(row) for row in csv.DictReader(handle)]
    for row in rows:
        for field in _FLOAT_FIELDS:
            row[field] = float(row[field])
    return rows


# (environment, family, normalization, retrieval) of one summary row.
_Key = tuple[str, str, str, str]


def _index(summary: Sequence[Mapping[str, Any]], layout: TableLayout) -> dict[_Key, Mapping[str, Any]]:
    index: dict[_Key, Mapping[str, Any]] = {}
    for row in summary:
        if row["difficulty_group"] != layout.difficulty_group or row["topic_group"] != layout.topic_group:
            continue
        key = (str(row["environment"]), str(row["family"]), str(row["normalization"]), str(row["retrieval"]))
        if key in index:
            raise ValueError(f"duplicate summary row for {key}")
        index[key] = row
    return index


def _lookup(index: Mapping[_Key, Mapping[str, Any]], key: _Key) -> Mapping[str, Any]:
    if key not in index:
        raise KeyError(f"method summary has no row for environment/family/normalization/retrieval {key}")
    return index[key]


def steering_main_rows(summary: Sequence[Mapping[str, Any]], layout: TableLayout | None = None) -> list[SteeringRow]:
    """Assemble the Tab. 1 rows (baselines, then SAEs by family and normalization) from summary rows."""
    layout = layout or load_layout()
    index = _index(summary, layout)
    rows: list[SteeringRow] = []
    for group, label in layout.baselines:
        cells = []
        for environment, _ in layout.environments:
            source = _lookup(index, (environment, group, _SHARED, _SHARED))
            for retrieval, _ in layout.retrievals:
                for metric, _, _ in layout.metrics:
                    cells.append(
                        SteeringCell(
                            environment=environment,
                            retrieval=retrieval,
                            metric=metric,
                            mean=float(source[f"{metric}_mean"]),
                            std=float(source[f"{metric}_std"]),
                            bold=False,
                        )
                    )
        rows.append(SteeringRow(label, "--", group, _SHARED, tuple(cells)))
    for family, family_label in layout.families:
        for position, (normalization, normalization_label) in enumerate(layout.normalizations):
            cells = []
            for environment, _ in layout.environments:
                by_retrieval = {
                    retrieval: _lookup(index, (environment, family, normalization, retrieval))
                    for retrieval, _ in layout.retrievals
                }
                for retrieval, _ in layout.retrievals:
                    for metric, _, higher_is_better in layout.metrics:
                        mean = float(by_retrieval[retrieval][f"{metric}_mean"])
                        others = [
                            float(row[f"{metric}_mean"]) for name, row in by_retrieval.items() if name != retrieval
                        ]
                        better = all((mean > other) if higher_is_better else (mean < other) for other in others)
                        cells.append(
                            SteeringCell(
                                environment=environment,
                                retrieval=retrieval,
                                metric=metric,
                                mean=mean,
                                std=float(by_retrieval[retrieval][f"{metric}_std"]),
                                bold=better,
                            )
                        )
            label = family_label if position == 0 else ""
            rows.append(SteeringRow(label, normalization_label, family, normalization, tuple(cells)))
    return rows


def format_value(value: float, layout: TableLayout) -> str:
    """Scale and round one value as printed in the table (``--`` for NaN)."""
    if math.isnan(value):
        return "--"
    return f"{value * layout.scale:.{layout.decimals}f}"


def _latex_cell(cell: SteeringCell, layout: TableLayout) -> str:
    mean = format_value(cell.mean, layout)
    if cell.bold:
        mean = rf"\mathbf{{{mean}}}"
    return rf"\SteeringResult{{{mean}}}{{{format_value(cell.std, layout)}}}"


def render_latex(rows: Sequence[SteeringRow], layout: TableLayout | None = None) -> str:
    """The ``tabular`` of Tab. 1; ``\\SteeringResult{mean}{sd}`` is defined if the document has not."""
    layout = layout or load_layout()
    per_environment = len(layout.retrievals) * len(layout.metrics)
    columns = len(layout.environments) * per_environment
    lines = [
        r"\providecommand{\SteeringResult}[2]{\ensuremath{#1{\scriptstyle\,\pm\,#2}}}",
        rf"\begin{{tabular}}{{@{{}}ll{'r' * columns}@{{}}}}",
        r"\toprule",
        "& & "
        + " & ".join(rf"\multicolumn{{{per_environment}}}{{c}}{{{label}}}" for _, label in layout.environments)
        + r" \\",
        "".join(
            rf"\cmidrule(lr){{{3 + index * per_environment}-{2 + (index + 1) * per_environment}}}"
            for index in range(len(layout.environments))
        ),
        "& & "
        + " & ".join(
            rf"\multicolumn{{{len(layout.metrics)}}}{{c}}{{{label}}}"
            for _ in layout.environments
            for _, label in layout.retrievals
        )
        + r" \\",
        "".join(
            rf"\cmidrule(lr){{{3 + index * len(layout.metrics)}-{2 + (index + 1) * len(layout.metrics)}}}"
            for index in range(len(layout.environments) * len(layout.retrievals))
        ),
        "Method & Input & "
        + " & ".join(
            rf"\multicolumn{{1}}{{c}}{{{label}}}"
            for _ in layout.environments
            for _ in layout.retrievals
            for _, label, _ in layout.metrics
        )
        + r" \\",
        r"\midrule",
    ]
    baseline_count = len(layout.baselines)
    for position, row in enumerate(rows):
        if position == baseline_count or (position > baseline_count and row.label):
            lines.append(r"\midrule")
        cells = " & ".join(_latex_cell(cell, layout) for cell in row.cells)
        lines.append(f"{row.label} & {row.input_label} & {cells} " + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(lines)


def render_markdown(rows: Sequence[SteeringRow], layout: TableLayout | None = None) -> str:
    """Tab. 1 as a Markdown table (values x scale; bold as ``**...**``; columns named by metric ID)."""
    layout = layout or load_layout()
    headers = ["Method", "Input"] + [
        f"{environment} {retrieval} {metric}"
        for _, environment in layout.environments
        for _, retrieval in layout.retrievals
        for metric, _, _ in layout.metrics
    ]
    lines = ["| " + " | ".join(headers) + " |", "| --- | --- |" + " ---: |" * (len(headers) - 2)]
    for row in rows:
        values = []
        for cell in row.cells:
            text = f"{format_value(cell.mean, layout)} ± {format_value(cell.std, layout)}"
            values.append(f"**{text}**" if cell.bold else text)
        lines.append("| " + " | ".join([row.label, row.input_label, *values]) + " |")
    return "\n".join(lines) + "\n"
