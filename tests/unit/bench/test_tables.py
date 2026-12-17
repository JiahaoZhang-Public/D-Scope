"""The Tab. 1 renderer (``dscope.bench.tables``)."""

from __future__ import annotations

import csv
import math
import re
from pathlib import Path
from typing import Any

import pytest
import yaml

from dscope.bench.tables import (
    DEFAULT_LAYOUT,
    TableLayout,
    format_value,
    load_layout,
    read_method_summary,
    render_latex,
    render_markdown,
    steering_main_rows,
)

ROOT = Path(__file__).resolve().parents[3]
LAYOUT = load_layout()
CELL = re.compile(r"\\SteeringResult\{(?:\\mathbf\{(?P<bold>[^{}]*)\}|(?P<plain>[^{}]*))\}\{(?P<sd>[^{}]*)\}")


def _summary(*, tie: bool = False) -> list[dict[str, Any]]:
    """Synthetic all/all summary rows for every Tab. 1 method; contrastive has the larger Delta."""
    rows: list[dict[str, Any]] = []
    for environment, _ in LAYOUT.environments:
        for group, _ in LAYOUT.baselines:
            rows.append(_entry(environment, group, group, "shared", "shared", 0.030, 0.2))
        for family_index, (family, _) in enumerate(LAYOUT.families):
            for norm_index, (normalization, _) in enumerate(LAYOUT.normalizations):
                base = 0.010 + 0.001 * family_index + 0.0001 * norm_index
                for strategy in ("direct", "contrastive"):
                    region = base + (0.0 if tie or strategy == "direct" else 0.005)
                    lpips = 0.15 + (0.01 if strategy == "contrastive" else 0.0)
                    group = f"sae__unit__layer_14__{normalization}__{family}__{strategy}"
                    rows.append(_entry(environment, group, family, normalization, strategy, region, lpips))
    rows.append({**rows[0], "difficulty_group": "explicit-conflict", "region_delta_mean": 9.0})
    return rows


def _entry(
    environment: str,
    group: str,
    family: str,
    normalization: str,
    strategy: str,
    region: float,
    lpips: float,
) -> dict[str, Any]:
    return {
        "environment": environment,
        "method_group": group,
        "family": family,
        "normalization": normalization,
        "retrieval": strategy,
        "difficulty_group": "all",
        "topic_group": "all",
        "n_seeds": 3,
        "region_delta_mean": region,
        "region_delta_std": 0.0004,
        "lpips_out_mean": lpips,
        "lpips_out_std": 0.0021,
    }


def test_layout_file_is_the_default_layout() -> None:
    raw = yaml.safe_load((ROOT / "configs/paper/steering_benchmark/tables.yaml").read_text(encoding="utf-8"))
    assert raw["steering_main"] == DEFAULT_LAYOUT
    assert load_layout(ROOT / "configs/paper/steering_benchmark/tables.yaml") == TableLayout.from_mapping(
        DEFAULT_LAYOUT
    )


def test_rows_follow_the_paper_order_and_bold_the_better_strategy() -> None:
    rows = steering_main_rows(_summary())

    assert [(row.label, row.input_label) for row in rows[:4]] == [
        ("No intervention", "--"),
        ("Oracle Prompt", "--"),
        ("Oracle Dense", "--"),
        ("L1", "None"),
    ]
    assert len(rows) == 18 and all(len(row.cells) == 12 for row in rows)
    assert [row.label for row in rows[3:]].count("") == 12
    sae = rows[3]
    by_key = {(cell.environment, cell.retrieval, cell.metric): cell for cell in sae.cells}
    assert by_key[("sana_student_default", "contrastive", "region_delta")].bold
    assert not by_key[("sana_student_default", "direct", "region_delta")].bold
    assert by_key[("sana_student_default", "direct", "lpips_out")].bold
    assert not any(cell.bold for row in rows[:3] for cell in row.cells)
    assert [cell.retrieval for cell in rows[1].cells[:4]] == ["direct", "direct", "contrastive", "contrastive"]


def test_exact_ties_are_not_bold() -> None:
    rows = steering_main_rows(_summary(tie=True))
    assert not any(cell.bold for row in rows for cell in row.cells if cell.metric == "region_delta")


def test_values_are_scaled_and_rounded() -> None:
    assert format_value(0.0388367678095936, LAYOUT) == "38.8"
    assert format_value(3.987264240796812e-05, LAYOUT) == "0.0"
    assert format_value(0.0, LAYOUT) == "0.0"
    assert format_value(math.nan, LAYOUT) == "--"


def test_latex_cells_parse_back_to_the_rows() -> None:
    rows = steering_main_rows(_summary())
    text = render_latex(rows)
    assert text.startswith(r"\providecommand{\SteeringResult}")
    assert r"\begin{tabular}{@{}llrrrrrrrrrrrr@{}}" in text and text.rstrip().endswith(r"\end{tabular}")
    body = text.split(r"\midrule", 1)[1]
    parsed = [list(CELL.finditer(line)) for line in body.splitlines() if r"\SteeringResult" in line]
    assert len(parsed) == 18
    for row, matches in zip(rows, parsed, strict=True):
        assert len(matches) == 12
        for cell, match in zip(row.cells, matches, strict=True):
            mean = match["bold"] if match["bold"] is not None else match["plain"]
            assert (mean, match["sd"], match["bold"] is not None) == (
                format_value(cell.mean, LAYOUT),
                format_value(cell.std, LAYOUT),
                cell.bold,
            )
    assert text.count(r"\midrule") == 4  # header, baselines, then before TopK and JumpReLU


def test_markdown_rendering_marks_bold_cells() -> None:
    text = render_markdown(steering_main_rows(_summary()))
    lines = text.splitlines()
    assert lines[0].startswith("| Method | Input | SANA Student Direct region_delta")
    assert len(lines) == 2 + 18
    assert "**15.0 ± 0.4**" in lines[5]


def test_missing_and_duplicate_rows_are_errors() -> None:
    summary = [row for row in _summary() if row["method_group"] != "dense"]
    with pytest.raises(KeyError, match="dense"):
        steering_main_rows(summary)
    with pytest.raises(ValueError, match="duplicate"):
        steering_main_rows([*_summary(), _summary()[0]])


def test_read_method_summary_converts_the_value_columns(tmp_path: Path) -> None:
    path = tmp_path / "method_summary.csv"
    rows = _summary()
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    loaded = read_method_summary(path)
    assert loaded[0]["region_delta_mean"] == pytest.approx(0.03)
    assert steering_main_rows(loaded) == steering_main_rows(rows)
    (tmp_path / "bad.yaml").write_text("other: {}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="steering_main"):
        load_layout(tmp_path / "bad.yaml")
