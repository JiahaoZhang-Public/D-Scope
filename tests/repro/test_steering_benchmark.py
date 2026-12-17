"""Tab. 1 and the steering-benchmark tables reproduce from the stored per-condition metrics of the paper run.

Reads ``$DSCOPE_REPRO_DATA/steering_benchmark_run/`` (``e303_run/`` in older
staging layouts): ``seeds/seed-<s>/data/<model>/metrics.parquet``
(every condition x 1,000 cases of one model and seed), the aggregate tables of
the paper (``aggregate/tables/``) and the executed protocol. The test runs
``dscope bench select --per-sample`` on each Parquet file and
``dscope bench summarize-seeds`` on the result, compares the tables with the
stored ones, and renders Tab. 1 with ``dscope bench table`` for comparison with
the paper's ``tab:steering-main`` (``tests/repro/data/tab_steering_main.tex``,
the table's ``tabular`` copied verbatim from the paper's ``main.tex``).
"""

from __future__ import annotations

import csv
import json
import re
import statistics
from pathlib import Path
from typing import Any

import pytest

from dscope.bench.data import load_benchmark
from dscope.bench.schema import load_cases
from dscope.bench.tables import format_value, load_layout, read_method_summary, render_latex, steering_main_rows
from dscope.cli import main

pytestmark = pytest.mark.repro

KEYS = ("environment", "method_group", "family", "normalization", "retrieval", "difficulty_group", "topic_group")
SUMMARY_VALUES = ("region_delta_mean", "region_delta_std", "lpips_out_mean", "lpips_out_std")
TOLERANCE = 1e-12
PAPER_TABLE = Path(__file__).resolve().parent / "data" / "tab_steering_main.tex"
CELL = re.compile(r"\\SteeringResult\{(?:\\mathbf\{(?P<bold>[^{}]*)\}|(?P<plain>[^{}]*))\}\{(?P<sd>[^{}]*)\}")


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


@pytest.fixture(scope="module")
def run_dir(steering_benchmark_run_dir: Path) -> Path:
    root = steering_benchmark_run_dir
    if not (root / "aggregate" / "tables" / "per-seed-metrics.csv").is_file():
        pytest.fail(f"missing the stored steering-benchmark run under {root}")
    return root


@pytest.fixture(scope="module")
def summary_dir(run_dir: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """``select --per-sample`` on every stored model-seed metrics file, then ``summarize-seeds``."""
    work = tmp_path_factory.mktemp("steering_benchmark")
    environments = json.loads((run_dir / "protocol" / "executed_protocol.json").read_text(encoding="utf-8"))
    for seed in environments["seeds"]:
        for environment, model in environments["environments"].items():
            metrics = run_dir / "seeds" / f"seed-{seed}" / "data" / model / "metrics.parquet"
            out = work / "selected" / f"seed-{seed}" / environment
            assert (
                main(
                    ["bench", "select", "--per-sample", "--split", "all", "--results", str(metrics), "--out", str(out)]
                )
                == 0
            )
    assert (
        main(["bench", "summarize-seeds", "--selected-root", str(work / "selected"), "--out", str(work / "summary")])
        == 0
    )
    return work / "summary"


def test_the_stored_benchmark_is_the_packaged_benchmark(run_dir: Path) -> None:
    assert load_cases(run_dir / "protocol" / "data" / "benchmark.jsonl") == load_benchmark()


def test_per_seed_metrics_reproduce(summary_dir: Path, run_dir: Path) -> None:
    ours = {tuple(row[key] for key in (*KEYS, "seed")): row for row in _read_csv(summary_dir / "per_seed_metrics.csv")}
    stored = {
        tuple(row[key] for key in (*KEYS, "seed")): row
        for row in _read_csv(run_dir / "aggregate" / "tables" / "per-seed-metrics.csv")
    }
    assert len(stored) == 5346
    assert set(ours) == set(stored)
    worst = max(
        abs(float(ours[key][metric]) - float(row[metric]))
        for key, row in stored.items()
        for metric in ("region_delta", "lpips_out")
    )
    assert worst <= TOLERANCE
    for seed in (0, 1, 2):
        per_seed = _read_csv(run_dir / "seeds" / f"seed-{seed}" / "tables" / "main-table.csv")
        assert len(per_seed) == 99
        for row in per_seed:
            key = tuple(row[name] for name in (*KEYS, "seed"))
            for metric in ("region_delta", "lpips_out"):
                assert abs(float(ours[key][metric]) - float(row[metric])) <= TOLERANCE


def test_method_summary_main_table_and_coverage_reproduce(summary_dir: Path, run_dir: Path) -> None:
    tables = run_dir / "aggregate" / "tables"
    ours = {tuple(row[key] for key in KEYS): row for row in _read_csv(summary_dir / "method_summary.csv")}
    stored = {tuple(row[key] for key in KEYS): row for row in _read_csv(tables / "method-summary.csv")}
    assert len(stored) == 1782 and set(ours) == set(stored)
    for name in ("method-summary.csv", "main-table.csv"):
        rows = _read_csv(tables / name)
        for row in rows:
            key = tuple(row[field] for field in KEYS)
            for value in SUMMARY_VALUES:
                assert abs(float(ours[key][value]) - float(row[value])) <= TOLERANCE, (name, key, value)
    assert len(_read_csv(tables / "main-table.csv")) == 99

    def canonical(rows: list[dict[str, str]]) -> list[tuple[Any, ...]]:
        return sorted(tuple(sorted(row.items())) for row in rows)

    assert canonical(_read_csv(summary_dir / "case_coverage.csv")) == canonical(_read_csv(tables / "case-coverage.csv"))


def _paper_rows() -> list[tuple[str, str, list[tuple[str, str, bool]]]]:
    text = "\n".join(re.sub(r"(?<!\\)%.*$", "", line) for line in PAPER_TABLE.read_text(encoding="utf-8").splitlines())
    body = text.split(r"\midrule", 1)[1]
    rows = []
    for raw in body.split(r"\\"):
        cells = list(CELL.finditer(raw))
        if not cells:
            continue
        fields = [field.strip() for field in raw[: cells[0].start()].replace(r"\midrule", "").split("&")]
        rows.append(
            (
                fields[0],
                fields[1],
                [
                    (
                        match["bold"] if match["bold"] is not None else match["plain"],
                        match["sd"],
                        match["bold"] is not None,
                    )
                    for match in cells
                ],
            )
        )
    return rows


def test_tab1_reproduces_every_paper_cell(summary_dir: Path, tmp_path: Path) -> None:
    out = tmp_path / "tab1.tex"
    assert main(["bench", "table", "--summary", str(summary_dir / "method_summary.csv"), "--out", str(out)]) == 0
    layout = load_layout()
    rows = steering_main_rows(read_method_summary(summary_dir / "method_summary.csv"), layout)
    assert out.read_text(encoding="utf-8") == render_latex(rows, layout)
    paper = _paper_rows()
    assert len(paper) == 18
    checked = 0
    for ours, (label, input_label, cells) in zip(rows, paper, strict=True):
        assert (ours.label, ours.input_label) == (label, input_label)
        assert len(cells) == len(ours.cells) == 12
        for cell, (mean, sd, bold) in zip(ours.cells, cells, strict=True):
            where = (label, input_label, cell.environment, cell.retrieval, cell.metric)
            assert (format_value(cell.mean, layout), format_value(cell.std, layout)) == (mean, sd), where
            assert cell.bold is bold, where
            checked += 1
    assert checked == 216


def test_section_4_3_ratios_to_oracle_dense(summary_dir: Path) -> None:
    """The Sec. 4.3 numbers: SAE Delta range and mean, and the share of Oracle Dense with contrastive retrieval.

    The text reports the shares as integers: best 86 / 78 / 86 % and mean
    79 / 69 / 82 %. The SANA-teacher mean is 81.47 %, which the text rounds via
    one decimal (81.5) to 82.
    """
    rows = [
        row
        for row in _read_csv(summary_dir / "method_summary.csv")
        if row["difficulty_group"] == row["topic_group"] == "all"
        and row["family"] in {"vanilla_l1", "topk", "jumprelu"}
    ]
    deltas = [1000 * float(row["region_delta_mean"]) for row in rows]
    assert (f"{min(deltas):.1f}", f"{max(deltas):.1f}", f"{statistics.fmean(deltas):.1f}") == ("13.8", "33.4", "23.1")
    best, mean = [], []
    for environment in ("sana_student_default", "nitro_student_default", "sana_teacher_default"):
        shares = [
            float(row["region_delta_pct_of_dense"])
            for row in rows
            if row["environment"] == environment and row["retrieval"] == "contrastive"
        ]
        assert len(shares) == 15
        best.append(f"{max(shares):.1f}")
        mean.append(f"{statistics.fmean(shares):.1f}")
    assert best == ["85.9", "78.1", "86.2"]
    assert mean == ["78.8", "68.6", "81.5"]
