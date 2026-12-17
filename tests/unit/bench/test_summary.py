"""Seed summaries, the lightweight aggregate and result loading (``dscope.bench.summary``)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from dscope.bench.summary import (
    aggregate_lightweight,
    common_population,
    is_valid_row,
    load_result_rows,
    load_selected_root,
    method_fields,
    per_seed_metrics,
    percent_of_reference,
    summarize_over_seeds,
)

UNIT = "sana_sprint_0.6b__layer_14__mean_center_mean__vanilla_l1"


def _row(
    case_id: str, region: float | None, lpips: float | None, *, seed: int = 0, valid: bool = True
) -> dict[str, Any]:
    return {
        "case_id": case_id,
        "seed": seed,
        "mask_valid": valid,
        "region_delta": region,
        "lpips_out": lpips,
        "error": None,
    }


@pytest.fixture
def cases(kit: SimpleNamespace) -> list[Any]:
    return [
        kit.case("c1", target_id="color-001"),
        kit.case("c2", target_id="color-001", difficulty="explicit-conflict"),
        kit.case("c3", target_id="state-001", topic="state"),
    ]


def test_method_fields_split_sae_groups() -> None:
    assert method_fields(f"sae__{UNIT}__direct") == {
        "family": "vanilla_l1",
        "normalization": "mean_center_mean",
        "retrieval": "direct",
    }
    assert method_fields("dense") == {"family": "dense", "normalization": "shared", "retrieval": "shared"}
    with pytest.raises(ValueError, match="normalization"):
        method_fields("sae__short__direct")


def test_is_valid_row() -> None:
    assert is_valid_row({"mask_valid": True, "error": None, "region_delta": 0.1, "lpips_out": 0.2})
    assert is_valid_row({"mask_valid": True, "error": "", "region_delta": 0.1, "lpips_out": 0.2})
    assert not is_valid_row({"mask_valid": None, "region_delta": 0.1, "lpips_out": 0.2})
    assert not is_valid_row({"mask_valid": True, "region_delta": float("nan"), "lpips_out": 0.2})
    assert not is_valid_row({"mask_valid": True, "region_delta": 0.1, "lpips_out": None})


def test_seed_means_use_the_population_valid_in_every_group(cases: list[Any]) -> None:
    groups = {
        "dense": [_row("c1", 0.4, 0.2), _row("c2", 0.2, 0.4), _row("c3", None, None)],
        f"sae__{UNIT}__direct": [_row("c1", 0.2, 0.1), _row("c2", 0.1, 0.3), _row("c3", 0.9, 0.9)],
        "no_intervention": [_row("c1", 0.0, 0.0), _row("c2", 0.0, 0.0), _row("c3", 0.0, 0.0, valid=False)],
    }

    assert common_population(groups) == {"c1", "c2"}
    rows, coverage = per_seed_metrics({("env", 0): groups}, cases)

    assert coverage == [
        {"environment": "env", "seed": 0, "common_cases": 2, "under-specified": 1, "explicit-conflict": 1}
    ]
    overall = {row["method_group"]: row for row in rows if row["difficulty_group"] == row["topic_group"] == "all"}
    assert overall[f"sae__{UNIT}__direct"]["region_delta"] == pytest.approx(0.15)
    assert overall["dense"]["lpips_out"] == pytest.approx(0.3)
    assert overall["dense"]["n"] == 2
    assert not any(row["topic_group"] == "state" for row in rows)
    with pytest.raises(ValueError, match="share no valid case"):
        common_population({"a": [_row("c1", 0.1, 0.1)], "b": [_row("c2", 0.1, 0.1)]})
    with pytest.raises(ValueError, match="no method groups"):
        common_population({})


def test_duplicate_case_seed_rows_are_an_error(cases: list[Any]) -> None:
    groups = {"dense": [_row("c1", 0.4, 0.2), _row("c1", 0.4, 0.2)]}
    with pytest.raises(ValueError, match="duplicate case-seed rows"):
        per_seed_metrics({("env", 0): groups}, cases)


def test_seed_summary_reports_mean_sample_sd_and_share_of_dense() -> None:
    per_seed = []
    for seed, (dense, sae) in enumerate([(0.30, 0.24), (0.34, 0.30), (0.32, 0.27)]):
        for group, value in (("dense", dense), (f"sae__{UNIT}__contrastive", sae)):
            per_seed.append(
                {
                    "environment": "env",
                    "method_group": group,
                    **method_fields(group),
                    "difficulty_group": "all",
                    "topic_group": "all",
                    "seed": seed,
                    "region_delta": value,
                    "lpips_out": 0.1,
                }
            )

    summary = {row["method_group"]: row for row in percent_of_reference(summarize_over_seeds(per_seed))}

    sae = summary[f"sae__{UNIT}__contrastive"]
    assert sae["n_seeds"] == 3
    assert sae["region_delta_mean"] == pytest.approx(0.27)
    assert sae["region_delta_std"] == pytest.approx(0.03)
    assert sae["region_delta_pct_of_dense"] == pytest.approx(100 * 0.27 / 0.32)
    assert summary["dense"]["region_delta_pct_of_dense"] == pytest.approx(100.0)
    single = summarize_over_seeds(per_seed[:2])
    assert all(row["region_delta_std"] != row["region_delta_std"] for row in single)  # NaN for one seed
    with pytest.raises(ValueError, match="duplicate seeds"):
        summarize_over_seeds([per_seed[0], per_seed[0]])
    zero = [dict(row) for row in summarize_over_seeds(per_seed)]
    for row in zero:
        if row["method_group"] == "dense":
            row["region_delta_mean"] = 0.0
    assert all(row["region_delta_pct_of_dense"] is None for row in percent_of_reference(zero))


def test_lightweight_aggregate_uses_common_valid_population(kit: SimpleNamespace) -> None:
    cases = [
        kit.case("color-001-ctx01", split="test"),
        kit.case("state-001-ctx01", topic="state", split="test"),
        kit.case("color-002-ctx01", split="dev"),
    ]
    rows = {
        "a": [_row("color-001-ctx01", 0.2, 0.1), _row("state-001-ctx01", 0.4, 0.2), _row("color-002-ctx01", 0.9, 0.9)],
        "b": [
            _row("color-001-ctx01", 0.1, 0.3),
            _row("state-001-ctx01", 0.9, 0.9, valid=False),
            _row("color-002-ctx01", 0.9, 0.9),
        ],
    }

    aggregate = aggregate_lightweight(rows, cases, split="test", n_boot=0)

    assert aggregate["evaluation"] == "region_siglip_delta_and_lpips_out"
    assert aggregate["common_population"] == 1
    assert aggregate["conditions"]["a"]["overall"]["region_delta"] == 0.2
    assert aggregate["conditions"]["b"]["overall"]["lpips_out"] == 0.3
    assert aggregate["conditions"]["a"]["overall"]["region_delta_ci"] == (None, None)
    assert aggregate_lightweight(rows, cases, split="all", n_boot=0)["common_population"] == 2
    with pytest.raises(ValueError, match="must not be empty"):
        aggregate_lightweight({}, cases)


def test_load_result_rows_reads_jsonl_directories_and_parquet(tmp_path: Path) -> None:
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    directory = tmp_path / "results"
    directory.mkdir()
    rows = [_row("c1", 0.1, 0.2) | {"condition": "b__rho0p1"}, _row("c2", 0.3, None) | {"condition": "a__rho0p1"}]
    for row in rows:
        (directory / f"{row['condition']}.jsonl").write_text(json.dumps(row) + "\n\n", encoding="utf-8")
    from_jsonl = load_result_rows(directory)
    assert list(from_jsonl) == ["a__rho0p1", "b__rho0p1"]
    assert from_jsonl["b__rho0p1"] == [rows[0]]

    parquet = tmp_path / "metrics.parquet"
    pq.write_table(pa.Table.from_pylist(rows), parquet)
    from_parquet = load_result_rows(parquet)
    assert from_parquet == from_jsonl
    pq.write_table(pa.Table.from_pylist([{"case_id": "c1"}]), tmp_path / "bad.parquet")
    with pytest.raises(ValueError, match="condition"):
        load_result_rows(tmp_path / "bad.parquet")


def test_load_selected_root_reads_seed_environment_directories(tmp_path: Path) -> None:
    for seed in (0, 1):
        directory = tmp_path / f"seed-{seed}" / "env"
        directory.mkdir(parents=True)
        (directory / "dense.jsonl").write_text(json.dumps(_row("c1", 0.1, 0.1, seed=seed)) + "\n", encoding="utf-8")
    selected = load_selected_root(tmp_path)
    assert sorted(selected) == [("env", 0), ("env", 1)]
    assert selected[("env", 1)]["dense"][0]["seed"] == 1
    with pytest.raises(FileNotFoundError, match="seed-"):
        load_selected_root(tmp_path / "missing")
