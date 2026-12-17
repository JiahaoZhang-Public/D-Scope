"""Benchmark records, the spec builder and the packaged benchmark data (``dscope.bench.schema/build/data``)."""

from __future__ import annotations

import hashlib
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from dscope.bench import data
from dscope.bench.build import build, compile_target, load_spec, spec_errors
from dscope.bench.schema import (
    CONTEXTS_PER_TARGET,
    EXPLICIT_CONFLICT,
    TARGETS_PER_TOPIC,
    TOPICS,
    UNDER_SPECIFIED,
    BenchmarkCase,
    case_errors,
    cases_by_id,
    load_cases,
    save_cases,
    validate_dataset,
)

ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> tuple[list[BenchmarkCase], dict[str, Any], Path]:
    out = tmp_path_factory.mktemp("data")
    cases, splits = build(data.specs_dir(), out)
    return cases, splits, out


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_specs_have_no_errors() -> None:
    for topic in TOPICS:
        spec = load_spec(data.specs_dir() / f"{topic}.yaml")
        assert spec_errors(spec, topic) == []


def test_dataset_invariants(built: tuple[list[BenchmarkCase], dict[str, Any], Path]) -> None:
    cases, _, _ = built
    assert validate_dataset(cases) == []
    assert len(cases) == len(TOPICS) * TARGETS_PER_TOPIC * CONTEXTS_PER_TARGET


def test_difficulty_pairing_shares_scene(built: tuple[list[BenchmarkCase], dict[str, Any], Path]) -> None:
    cases, _, _ = built
    by_id = cases_by_id(cases)
    us = by_id["color-001-ctx01"]
    ec = by_id["color-001-ctx06"]
    assert us.difficulty == UNDER_SPECIFIED
    assert ec.difficulty == EXPLICIT_CONFLICT
    # Matched pair: same target prompt (same scene), different source prompts.
    assert us.target_prompt == ec.target_prompt
    assert us.source_prompt != ec.source_prompt
    assert ec.source_conflict_concept and ec.vqa_source_question
    assert us.source_conflict_concept is None and us.vqa_source_question is None


def test_splits_are_balanced(built: tuple[list[BenchmarkCase], dict[str, Any], Path]) -> None:
    cases, splits, _ = built
    assert len(splits["dev_targets"]) == 20
    assert len(splits["test_targets"]) == 80
    dev_cases = [c for c in cases if c.split == "dev"]
    assert len(dev_cases) == 200
    for topic in TOPICS:
        assert sum(t.startswith(topic) for t in splits["dev_targets"]) == 4


def test_jsonl_roundtrip(built: tuple[list[BenchmarkCase], dict[str, Any], Path], tmp_path: Path) -> None:
    cases, _, _ = built
    path = tmp_path / "bench.jsonl"
    save_cases(cases, path)
    loaded = load_cases(path)
    assert loaded == cases
    assert isinstance(loaded[0], BenchmarkCase)


def test_packaged_benchmark_is_the_deterministic_build(built: tuple[list[BenchmarkCase], dict[str, Any], Path]) -> None:
    cases, _, out = built
    assert data.load_benchmark() == cases
    assert _sha256(out / "benchmark.jsonl") == _sha256(data.benchmark_path()) == data.BENCHMARK_SHA256
    assert _sha256(out / "splits.json") == _sha256(data.splits_path()) == data.SPLITS_SHA256


def test_packaged_data_lives_in_the_repository_benchmarks_directory() -> None:
    assert data.benchmark_root() == ROOT / "benchmarks" / "fsgs"
    assert (data.benchmark_root() / "DATASHEET.md").is_file()
    assert sorted(path.stem for path in data.specs_dir().glob("*.yaml")) == sorted(TOPICS)


def test_missing_packaged_data_is_reported(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(data, "_PACKAGED", tmp_path / "packaged")
    monkeypatch.setattr(data, "_CHECKOUT", tmp_path / "checkout")
    with pytest.raises(FileNotFoundError, match="FSGS-Bench data"):
        data.benchmark_root()


def test_packaged_copy_takes_precedence(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    packaged = tmp_path / "packaged"
    packaged.mkdir()
    (packaged / "benchmark.jsonl").write_text("", encoding="utf-8")
    monkeypatch.setattr(data, "_PACKAGED", packaged)
    assert data.benchmark_root() == packaged


def test_case_errors_report_every_field_rule(kit: SimpleNamespace) -> None:
    good = kit.case()
    assert case_errors(good) == []
    bad = replace(
        good,
        topic="weather",
        difficulty="easy",
        split="val",
        case_id="other-001-ctx01",
        source_prompt="",
        vqa_target_question="no mark",
        target_prompt=good.source_prompt,
    )
    errors = case_errors(bad)
    assert any("unknown topic" in error for error in errors)
    assert any("unknown difficulty" in error for error in errors)
    assert any("unknown split" in error for error in errors)
    assert any("does not extend target_id" in error for error in errors)
    assert any("empty field 'source_prompt'" in error for error in errors)
    assert any("must end with '?'" in error for error in errors)
    conflict = kit.case(difficulty=EXPLICIT_CONFLICT)
    assert case_errors(conflict) == []
    assert any(
        "requires source_conflict_concept" in error
        for error in case_errors(replace(conflict, source_conflict_concept=None))
    )
    assert any(
        "null conflict fields" in error for error in case_errors(replace(good, source_conflict_concept="blue dress"))
    )


def test_validate_dataset_counts_targets_and_splits(built: tuple[list[BenchmarkCase], dict[str, Any], Path]) -> None:
    cases, _, _ = built
    errors = validate_dataset([*cases[:-1], cases[0]])
    assert "duplicate case_ids present" in errors
    assert any("difficulty split" in error for error in errors)
    assert validate_dataset(cases[:10])[0].startswith("expected 1000 cases")


def test_spec_errors_and_compiled_contexts() -> None:
    spec = load_spec(data.specs_dir() / "color.yaml")
    target = spec["targets"][0]
    compiled = compile_target(target, "color", "dev")
    assert [case.case_id for case in compiled] == [f"{target['id']}-ctx{index:02d}" for index in range(1, 11)]
    assert [case.difficulty for case in compiled[:5]] == [UNDER_SPECIFIED] * 5
    broken = {**spec, "targets": [{**target, "scenes": target["scenes"][:4], "vqa_target": "no mark"}]}
    errors = spec_errors(broken, "color")
    assert any("expected 20 targets" in error for error in errors)
    assert any("expected 5 scenes" in error for error in errors)
    assert any("vqa_target must end with '?'" in error for error in errors)


def test_build_refuses_invalid_specs(tmp_path: Path) -> None:
    specs = tmp_path / "specs"
    specs.mkdir()
    for topic in TOPICS:
        (specs / f"{topic}.yaml").write_text(f"topic: {topic}\ntargets: []\n", encoding="utf-8")
    with pytest.raises(ValueError, match="spec validation failed"):
        build(specs, tmp_path / "out")
    assert not (tmp_path / "out").exists()
