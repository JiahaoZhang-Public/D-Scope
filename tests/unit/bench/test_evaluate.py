"""The benchmark evaluators without models (``dscope.bench.evaluate``)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from PIL import Image

from dscope.bench.evaluate import (
    EvalConfig,
    InMemoryScorer,
    evaluate_condition,
    score_reference_anchor,
    valid_metric_file,
)
from dscope.bench.runs import SOURCE_IMG, TARGET_IMG


def _rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_eval_config_ignores_unknown_keys() -> None:
    assert EvalConfig.from_dict({"dilation_px": 3, "seg_model": "x"}) == EvalConfig(dilation_px=3)
    assert EvalConfig() == EvalConfig(12, 0.15, 0.005, 0.5, 0.5)


def test_lightweight_evaluation_batches_models_and_writes_the_registered_metrics(
    tmp_path: Path, kit: SimpleNamespace
) -> None:
    condition = "method"
    cases = [kit.case("color-001-ctx01"), kit.case("color-002-ctx06", difficulty="explicit-conflict")]
    for case in cases:
        kit.write_reference(tmp_path, case, 0)
        kit.write_steered(tmp_path, condition, case, 0)
    siglip, lpips = kit.Scorer(), kit.Lpips()
    output = tmp_path / "results" / "method.jsonl"

    written = evaluate_condition(
        cases,
        tmp_path,
        condition,
        EvalConfig(dilation_px=1),
        output,
        [0],
        siglip=siglip,
        lpips_outside=lpips,
        progress=False,
        row_batch_size=2,
        siglip_batch_size=16,
        lpips_batch_size=4,
    )

    rows = _rows(output)
    assert written == 2
    assert [(row["case_id"], row["seed"]) for row in rows] == [("color-001-ctx01", 0), ("color-002-ctx06", 0)]
    for row in rows:
        assert set(row) == {
            "condition",
            "case_id",
            "seed",
            "judge_id",
            "error",
            "mask_valid",
            "region_delta",
            "lpips_out",
        }
        assert row["judge_id"] is None and row["error"] is None and row["mask_valid"] is True
        assert row["region_delta"] > 0 and row["lpips_out"] > 0
    assert siglip.batch_sizes == [16] and siglip.requests == [4]
    assert lpips.batch_sizes == [4]
    # Resumable: evaluated (case, seed) pairs are skipped.
    assert (
        evaluate_condition(
            cases, tmp_path, condition, EvalConfig(), output, [0], siglip=siglip, lpips_outside=lpips, progress=False
        )
        == 0
    )


def test_missing_inputs_and_empty_masks_are_recorded_not_scored(tmp_path: Path, kit: SimpleNamespace) -> None:
    condition = "method"
    empty, missing = kit.case("color-001-ctx01"), kit.case("color-001-ctx02")
    kit.write_reference(tmp_path, empty, 0, box=None)
    kit.write_steered(tmp_path, condition, empty, 0)
    kit.write_reference(tmp_path, missing, 0)
    output = tmp_path / "out.jsonl"

    evaluate_condition(
        [empty, missing],
        tmp_path,
        condition,
        EvalConfig(),
        output,
        [0],
        siglip=kit.Scorer(),
        lpips_outside=kit.Lpips(),
        progress=False,
    )

    first, second = _rows(output)
    assert first["error"] is None and first["mask_valid"] is False
    assert "region_delta" not in first and "lpips_out" not in first
    assert second["error"] == "missing input files" and "mask_valid" not in second
    with pytest.raises(ValueError, match="requires SigLIP and LPIPS"):
        evaluate_condition([empty], tmp_path, condition, EvalConfig(), output, [0], siglip=None, lpips_outside=None)


def test_anchors_resolve_to_the_references(tmp_path: Path, kit: SimpleNamespace) -> None:
    case = kit.case()
    kit.write_reference(tmp_path, case, 0)
    (tmp_path / "manifest.json").write_text(
        json.dumps({"conditions": {"no_intervention": {"reuse_source_reference": True}}})
    )
    output = tmp_path / "anchors.jsonl"
    for name in ("no_intervention", "prompt_rewrite"):
        evaluate_condition(
            [case],
            tmp_path,
            name,
            EvalConfig(dilation_px=1),
            output.with_name(f"{name}.jsonl"),
            [0],
            siglip=kit.Scorer(),
            lpips_outside=kit.Lpips(),
            progress=False,
        )
    no_intervention = _rows(output.with_name("no_intervention.jsonl"))[0]
    prompt_rewrite = _rows(output.with_name("prompt_rewrite.jsonl"))[0]
    assert no_intervention["region_delta"] == 0.0 and no_intervention["lpips_out"] == 0.0
    assert prompt_rewrite["region_delta"] > 0.0


def _scorer(tmp_path: Path, kit: SimpleNamespace, cases: list[Any], **kwargs: Any) -> tuple[InMemoryScorer, Any, Any]:
    siglip, lpips = kit.Scorer(), kit.Lpips()
    scorer = InMemoryScorer(
        cases=cases,
        seeds=[0],
        references=tmp_path / "refs",
        output=tmp_path / "run",
        load_siglip=lambda: siglip,
        load_lpips=lambda: lpips,
        **{"config": EvalConfig(dilation_px=1), **kwargs},
    )
    return scorer, siglip, lpips


def test_in_memory_scorer_applies_the_generation_validity_rule(tmp_path: Path, kit: SimpleNamespace) -> None:
    cases = [kit.case("color-001-ctx01"), kit.case("color-001-ctx02"), kit.case("color-001-ctx03")]
    kit.write_reference(tmp_path / "refs", cases[0], 0)
    kit.write_reference(tmp_path / "refs", cases[1], 0)
    kit.write_reference(tmp_path / "refs", cases[2], 0, box=None)
    scorer, siglip, lpips = _scorer(tmp_path, kit, cases, score_buffer_size=2, siglip_batch_size=64)
    steered = Image.new("RGB", (16, 16), (192, 64, 64))
    metadata = [
        {"case_id": "color-001-ctx01", "seed": 0, "rho": 0.3, "active_mask": True, "feature_id": 7,
         "retrieval_strategy": "direct", "retrieval_score": 0.25},
        {"case_id": "color-001-ctx02", "seed": 0, "rho": 0.3, "active_mask": False},
        {"case_id": "color-001-ctx03", "seed": 0, "rho": 0.3, "active_mask": True},
    ]  # fmt: skip
    condition = "sae__unit__direct__rho0p3"
    assert scorer.is_complete(condition) is False

    scorer.score_batch(condition, metadata, [steered, steered, steered])
    scorer.finish_condition(condition)
    scorer.close()

    rows = {row["case_id"]: row for row in _rows(scorer.metric_path(condition))}
    assert scorer.is_complete(condition)
    assert not scorer.metric_path(condition).with_suffix(".partial").exists()
    valid, inactive, empty = rows["color-001-ctx01"], rows["color-001-ctx02"], rows["color-001-ctx03"]
    assert valid["mask_valid"] is True and valid["region_delta"] > 0 and valid["lpips_out"] > 0
    assert (valid["feature_id"], valid["retrieval_strategy"], valid["retrieval_score"]) == (7, "direct", 0.25)
    assert (valid["topic"], valid["difficulty"], valid["target_id"], valid["rho"]) == (
        "color",
        "under-specified",
        "color-001",
        0.3,
    )
    # Inactive interventions and empty source masks are invalid and unscored.
    assert inactive["mask_valid"] is False and inactive["region_delta"] is None and inactive["lpips_out"] is None
    assert empty["active_mask"] is False and empty["mask_valid"] is False and empty["region_delta"] is None
    assert "feature_id" not in inactive
    assert siglip.batch_sizes == [64] and siglip.requests == [2]
    assert lpips.batch_sizes == [16, 16]


def test_in_memory_scorer_scores_each_source_crop_once(tmp_path: Path, kit: SimpleNamespace) -> None:
    case = kit.case()
    kit.write_reference(tmp_path / "refs", case, 0)
    scorer, siglip, _ = _scorer(tmp_path, kit, [case])
    image = Image.new("RGB", (16, 16), (192, 64, 64))
    for condition in ("a__rho0p1", "a__rho0p2"):
        scorer.score_batch(condition, [{"case_id": case.case_id, "seed": 0, "rho": 0.1, "active_mask": True}], [image])
        scorer.finish_condition(condition)
    assert siglip.requests == [2, 1]
    first = _rows(scorer.metric_path("a__rho0p1"))[0]
    second = _rows(scorer.metric_path("a__rho0p2"))[0]
    assert first["region_delta"] == second["region_delta"]


def test_in_memory_scorer_requires_every_row_and_finished_conditions(tmp_path: Path, kit: SimpleNamespace) -> None:
    cases = [kit.case("color-001-ctx01"), kit.case("color-001-ctx02")]
    for case in cases:
        kit.write_reference(tmp_path / "refs", case, 0)
    scorer, _, _ = _scorer(tmp_path, kit, cases)
    image = Image.new("RGB", (16, 16))
    scorer.score_batch(
        "x__rho0p1", [{"case_id": cases[0].case_id, "seed": 0, "rho": 0.1, "active_mask": True}], [image]
    )
    with pytest.raises(RuntimeError, match="unfinished conditions"):
        scorer.close()
    with pytest.raises(RuntimeError, match="1/2 rows"):
        scorer.finish_condition("x__rho0p1")
    with pytest.raises(RuntimeError, match="inactive condition"):
        scorer.finish_condition("never_started")
    with pytest.raises(ValueError, match="positive"):
        _scorer(tmp_path, kit, cases, score_buffer_size=0)


def test_score_reference_anchor_scores_source_and_target_references(tmp_path: Path, kit: SimpleNamespace) -> None:
    cases = [kit.case("color-001-ctx01"), kit.case("color-001-ctx02")]
    for case in cases:
        kit.write_reference(tmp_path / "refs", case, 0)
    scorer, _, _ = _scorer(tmp_path, kit, cases, score_buffer_size=1)

    assert score_reference_anchor(scorer, "no_intervention", image_name=SOURCE_IMG) == 2
    assert score_reference_anchor(scorer, "prompt_rewrite", image_name=TARGET_IMG) == 2
    assert score_reference_anchor(scorer, "prompt_rewrite", image_name=TARGET_IMG) == 0
    scorer.close()

    for row in _rows(scorer.metric_path("no_intervention")):
        assert (row["rho"], row["active_mask"], row["mask_valid"]) == (0.0, True, True)
        assert row["region_delta"] == 0.0 and row["lpips_out"] == 0.0
    assert all(row["region_delta"] > 0 for row in _rows(scorer.metric_path("prompt_rewrite")))
    with pytest.raises(ValueError, match="anchor image"):
        score_reference_anchor(scorer, "x", image_name="steered.png")


def test_valid_metric_file(tmp_path: Path) -> None:
    path = tmp_path / "m.jsonl"
    assert valid_metric_file(path, 1) is False
    path.write_text('{"case_id": "a", "seed": 0, "error": null}\n', encoding="utf-8")
    assert valid_metric_file(path, 1) is True
    assert valid_metric_file(path, 2) is False
    path.write_text('{"case_id": "a", "seed": 0, "error": "boom"}\n', encoding="utf-8")
    assert valid_metric_file(path, 1) is False
    path.write_text("not json\n", encoding="utf-8")
    assert valid_metric_file(path, 1) is False


def test_in_memory_scorer_rejects_non_finite_metrics(tmp_path: Path, kit: SimpleNamespace) -> None:
    case = kit.case()
    kit.write_reference(tmp_path / "refs", case, 0)
    # The default 12-pixel dilation covers the whole 16 x 16 image: LPIPS-out has no outside pixels.
    scorer, _, _ = _scorer(tmp_path, kit, [case], config=EvalConfig())
    image = Image.new("RGB", (16, 16), (192, 64, 64))
    with pytest.raises(RuntimeError, match="non-finite"):
        scorer.score_batch(
            "x__rho0p1", [{"case_id": case.case_id, "seed": 0, "rho": 0.1, "active_mask": True}], [image]
        )
        scorer.finish_condition("x__rho0p1")
