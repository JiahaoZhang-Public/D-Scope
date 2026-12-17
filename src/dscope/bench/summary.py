"""Seed-level aggregation of the benchmark (paper Tab. 1, Fig. 4, App. D).

Per-sample selected rows (``dscope.bench.selection``) are summarized per
environment and generation seed:

1. **Common valid population**: within one environment and seed, every method
   group is restricted to the case IDs that are valid (``mask_valid``, no error,
   finite metrics) in *all* groups (:func:`common_population`).
2. **Seed means** per method and stratum (every difficulty and topic, plus
   ``all``) over that population (:func:`per_seed_metrics`).
3. **Mean and sample SD over seeds**, seeds weighted equally
   (:func:`summarize_over_seeds`), and the **share of the Oracle Dense** target
   gain reached by each method (:func:`percent_of_reference`).

:func:`aggregate_lightweight` is the full protocol's alternative aggregation of
raw conditions over their common valid population with target-level bootstrap
confidence intervals; the paper does not report it.

Result rows are read from ``<results>/<condition>.jsonl`` or from a Parquet
file with a ``condition`` column (the original per-environment, per-seed
``metrics.parquet`` of the paper run; needs ``pyarrow``, the ``bench`` extra).
"""

from __future__ import annotations

import json
import math
import re
import statistics
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from dscope.bench.schema import DIFFICULTIES, TOPICS, BenchmarkCase
from dscope.bench.selection import DENSE_GROUP

__all__ = [
    "ALL",
    "KEY_FIELDS",
    "METRICS",
    "SHARED",
    "aggregate_lightweight",
    "common_population",
    "is_valid_row",
    "load_result_rows",
    "load_selected_root",
    "method_fields",
    "per_seed_metrics",
    "percent_of_reference",
    "summarize_over_seeds",
]

METRICS: tuple[str, ...] = ("region_delta", "lpips_out")
ALL = "all"
SHARED = "shared"
_SAE_GROUP_RE = re.compile(r"^sae__(?P<unit>.+)__(?P<retrieval>direct|contrastive)$")
KEY_FIELDS: tuple[str, ...] = (
    "environment",
    "method_group",
    "family",
    "normalization",
    "retrieval",
    "difficulty_group",
    "topic_group",
)


def load_result_rows(results: str | Path) -> dict[str, list[dict[str, Any]]]:
    """Load every condition's rows: ``<results>/<condition>.jsonl``, or a Parquet file grouped by ``condition``.

    Conditions are returned in sorted name order; rows keep their file order.
    """
    path = Path(results)
    if path.suffix == ".parquet" and path.is_file():
        return _parquet_result_rows(path)
    rows: dict[str, list[dict[str, Any]]] = {}
    for item in sorted(path.glob("*.jsonl")):
        with open(item, encoding="utf-8") as f:
            rows[item.stem] = [json.loads(line) for line in f if line.strip()]
    return rows


def _parquet_result_rows(path: Path) -> dict[str, list[dict[str, Any]]]:
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:  # pragma: no cover - depends on the optional extra
        raise ImportError("reading Parquet results requires pyarrow (pip install 'd-scope[bench]')") from exc
    table = pq.read_table(path)
    if "condition" not in table.column_names:
        raise ValueError(f"{path} has no 'condition' column")
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in table.to_pylist():
        grouped[str(row["condition"])].append(row)
    return {condition: grouped[condition] for condition in sorted(grouped)}


def load_selected_root(root: str | Path) -> dict[tuple[str, int], dict[str, list[dict[str, Any]]]]:
    """Read ``<root>/seed-<seed>/<environment>/<method_group>.jsonl`` written by ``select --per-sample``."""
    selected: dict[tuple[str, int], dict[str, list[dict[str, Any]]]] = {}
    for seed_dir in sorted(Path(root).glob("seed-*")):
        seed = int(seed_dir.name.removeprefix("seed-"))
        for environment_dir in sorted(path for path in seed_dir.iterdir() if path.is_dir()):
            selected[(environment_dir.name, seed)] = load_result_rows(environment_dir)
    if not selected:
        raise FileNotFoundError(f"no seed-*/<environment>/ directories under {root}")
    return selected


def method_fields(group: str) -> dict[str, str]:
    """Split an SAE group into SAE family, input normalization and retrieval strategy."""
    match = _SAE_GROUP_RE.match(group)
    if match is None:
        return {"family": group, "normalization": SHARED, "retrieval": SHARED}
    parts = match.group("unit").split("__")
    if len(parts) < 4:
        raise ValueError(f"SAE unit ID must end with __<normalization>__<family>: {group}")
    return {"family": parts[-1], "normalization": parts[-2], "retrieval": match.group("retrieval")}


def is_valid_row(row: Mapping[str, Any]) -> bool:
    """A selected row counts only with a valid source mask, no error and finite metrics."""
    if row.get("mask_valid") is not True or row.get("error") not in (None, ""):
        return False
    values = [row.get(metric) for metric in METRICS]
    return all(isinstance(value, int | float) and math.isfinite(float(value)) for value in values)


def common_population(selected: Mapping[str, Sequence[Mapping[str, Any]]]) -> set[str]:
    """Case IDs valid in every method group of one environment and seed."""
    populations = [{str(row["case_id"]) for row in rows if is_valid_row(row)} for rows in selected.values()]
    if not populations:
        raise ValueError("no method groups to aggregate")
    common = set.intersection(*populations)
    if not common:
        raise ValueError("method groups share no valid case")
    return common


def per_seed_metrics(
    selected: Mapping[tuple[str, int], Mapping[str, Sequence[Mapping[str, Any]]]],
    cases: Sequence[BenchmarkCase],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Seed means per method and stratum, plus the common-population size of each seed.

    ``selected`` maps ``(environment, seed)`` to method-group rows for that seed.
    Strata are every difficulty and topic plus ``all``.
    """
    by_id = {case.case_id: case for case in cases}
    rows_out: list[dict[str, Any]] = []
    coverage: list[dict[str, Any]] = []
    for (environment, seed), groups in sorted(selected.items()):
        common = common_population(groups)
        coverage.append(
            {
                "environment": environment,
                "seed": seed,
                "common_cases": len(common),
                **{
                    difficulty: sum(by_id[case_id].difficulty == difficulty for case_id in common)
                    for difficulty in DIFFICULTIES
                },
            }
        )
        for group, rows in sorted(groups.items()):
            kept = [row for row in rows if is_valid_row(row) and str(row["case_id"]) in common]
            if len({(str(row["case_id"]), int(row["seed"])) for row in kept}) != len(kept):
                raise ValueError(f"{environment}/{group} has duplicate case-seed rows")
            fields = method_fields(group)
            for difficulty in (ALL, *DIFFICULTIES):
                for topic in (ALL, *TOPICS):
                    stratum = [
                        row
                        for row in kept
                        if difficulty in (ALL, by_id[str(row["case_id"])].difficulty)
                        and topic in (ALL, by_id[str(row["case_id"])].topic)
                    ]
                    if not stratum:
                        continue
                    rows_out.append(
                        {
                            "environment": environment,
                            "method_group": group,
                            **fields,
                            "difficulty_group": difficulty,
                            "topic_group": topic,
                            "seed": seed,
                            "n": len(stratum),
                            **{
                                metric: math.fsum(float(row[metric]) for row in stratum) / len(stratum)
                                for metric in METRICS
                            },
                        }
                    )
    return rows_out, coverage


def summarize_over_seeds(per_seed: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Mean and sample SD (n - 1) of seed means for every method and stratum."""
    grouped: dict[tuple[Any, ...], list[Mapping[str, Any]]] = defaultdict(list)
    for row in per_seed:
        grouped[tuple(row[field] for field in KEY_FIELDS)].append(row)
    summary = []
    for key, rows in sorted(grouped.items()):
        seeds = sorted(int(row["seed"]) for row in rows)
        if len(set(seeds)) != len(seeds):
            raise ValueError(f"duplicate seeds for {key}")
        entry: dict[str, Any] = dict(zip(KEY_FIELDS, key, strict=True))
        entry["n_seeds"] = len(rows)
        for metric in METRICS:
            values = [float(row[metric]) for row in rows]
            entry[f"{metric}_mean"] = statistics.fmean(values)
            entry[f"{metric}_std"] = statistics.stdev(values) if len(values) > 1 else math.nan
        summary.append(entry)
    return summary


def percent_of_reference(
    summary: Iterable[Mapping[str, Any]],
    *,
    reference_group: str = DENSE_GROUP,
    metric: str = "region_delta",
) -> list[dict[str, Any]]:
    """Add ``100 * mean / reference mean`` within each environment and stratum.

    With the default arguments this is the share of the Oracle Dense regional
    target gain reached by each method (the paper's "up to 86%").
    """
    rows = [dict(row) for row in summary]
    references = {
        (row["environment"], row["difficulty_group"], row["topic_group"]): float(row[f"{metric}_mean"])
        for row in rows
        if row["method_group"] == reference_group
    }
    column = f"{metric}_pct_of_{reference_group}"
    for row in rows:
        reference = references.get((row["environment"], row["difficulty_group"], row["topic_group"]))
        row[column] = None if not reference else 100.0 * float(row[f"{metric}_mean"]) / reference
    return rows


def _bootstrap_ci(
    rows: list[dict[str, Any]],
    stat: Callable[[list[dict[str, Any]]], float | None],
    n_boot: int,
    seed: int,
    alpha: float = 0.05,
) -> tuple[float | None, float | None]:
    """Percentile bootstrap over target concepts."""
    by_target: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_target.setdefault(r["target_id"], []).append(r)
    targets = sorted(by_target)
    if len(targets) < 2:
        return None, None
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(n_boot):
        sample = rng.choice(targets, size=len(targets), replace=True)
        pooled: list[dict[str, Any]] = []
        for t in sample:
            pooled.extend(by_target[t])
        value = stat(pooled)
        if value is not None:
            stats.append(value)
    if not stats:
        return None, None
    lo, hi = np.percentile(stats, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def _mean(rows: list[dict[str, Any]], key: str) -> float | None:
    vals = [r[key] for r in rows if r.get(key) is not None]
    return float(np.mean(vals)) if vals else None


def _lightweight_cell(rows: list[dict[str, Any]], n_boot: int, seed: int) -> dict[str, Any]:
    cell: dict[str, Any] = {
        "n": len(rows),
        "region_delta": _mean(rows, "region_delta"),
        "lpips_out": _mean(rows, "lpips_out"),
    }
    if rows:
        cell["region_delta_ci"] = _bootstrap_ci(rows, lambda values: _mean(values, "region_delta"), n_boot, seed)
        cell["lpips_out_ci"] = _bootstrap_ci(rows, lambda values: _mean(values, "lpips_out"), n_boot, seed)
    return cell


def aggregate_lightweight(
    rows_by_condition: Mapping[str, Sequence[Mapping[str, Any]]],
    cases: Sequence[BenchmarkCase],
    *,
    split: str = "test",
    n_boot: int = 1000,
    seed: int = 0,
) -> dict[str, Any]:
    """Aggregate the common valid population for the two-metric protocol."""
    if not rows_by_condition:
        raise ValueError("rows_by_condition must not be empty")
    case_index = {case.case_id: case for case in cases}
    selected_split = None if split == "all" else split
    indexed: dict[str, dict[tuple[str, int], dict[str, Any]]] = {}
    for condition, raw_rows in rows_by_condition.items():
        valid: dict[tuple[str, int], dict[str, Any]] = {}
        for raw in raw_rows:
            case = case_index.get(str(raw.get("case_id", "")))
            region = raw.get("region_delta")
            lpips = raw.get("lpips_out")
            if (
                case is None
                or (selected_split is not None and case.split != selected_split)
                or raw.get("error")
                or raw.get("mask_valid") is not True
                or not isinstance(region, (int, float))
                or not isinstance(lpips, (int, float))
                or not np.isfinite(float(region))
                or not np.isfinite(float(lpips))
            ):
                continue
            row = {
                **raw,
                "topic": case.topic,
                "difficulty": case.difficulty,
                "target_id": case.target_id,
                "split": case.split,
            }
            valid[(case.case_id, int(raw["seed"]))] = row
        indexed[condition] = valid
    common = set.intersection(*(set(rows) for rows in indexed.values()))
    if not common:
        raise ValueError("no common valid population across conditions")

    result: dict[str, Any] = {
        "evaluation": "region_siglip_delta_and_lpips_out",
        "split": split,
        "common_population": len(common),
        "conditions": {},
    }
    for condition, rows_by_key in sorted(indexed.items()):
        rows = [rows_by_key[key] for key in sorted(common)]
        result["conditions"][condition] = {
            "overall": _lightweight_cell(rows, n_boot, seed),
            "by_difficulty": {
                difficulty: _lightweight_cell([row for row in rows if row["difficulty"] == difficulty], n_boot, seed)
                for difficulty in DIFFICULTIES
            },
            "by_topic": {
                topic: _lightweight_cell([row for row in rows if row["topic"] == topic], n_boot, seed)
                for topic in TOPICS
            },
        }
    return result
