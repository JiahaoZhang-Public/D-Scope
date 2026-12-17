"""Check the reported scales, holdouts and strength controls against the recorded paper values."""

import pandas as pd
import pytest
from scripts.analysis import DATA, calibration, matched, ranks, tables
from scripts.steering_eval.replay import requests


def test_matched_cases_do_not_mix_incomplete_seeds():
    rows = pd.DataFrame(
        [
            (case, seed, arm, not (case == "a" and arm == "x" and seed == 2))
            for case in ("a", "b")
            for seed in range(3)
            for arm in ("x", "y")
        ],
        columns=["case_id", "seed", "method", "valid"],
    )
    assert matched(rows, ["method"]).case_id.tolist() == ["b"] * 6


def test_paper_comparisons():
    result = tables()
    assert result["nitro_depth"].layer.tolist() == [2, 8, 14, 20, 26]
    assert len(result["locality"]) == 10
    assert len(result["multi_edit"]) == 57
    illustrated = result["illustrated_edits"].set_index("case_id")
    assert len(illustrated) == 6
    assert illustrated.loc["red-striped-dress", "rho_1"] == 0.15
    assert illustrated.loc["red-dress-yellow-hair", "lpips_out"] == pytest.approx(0.0811, abs=0.00005)
    default = result["multi_edit"].set_index(["case_id", "seed"])
    assert default.loc[("red-striped-dress", 2), "rho_1"] == 0.10
    cal = result["calibration"].set_index(["selection", "method"])
    gain = cal.loc[("Calibration-test", "Contrastive minus Direct")]
    assert gain.cases == 495
    assert gain.dfn_delta_mean * 1000 == pytest.approx(14.91, abs=0.005)
    assert gain.dfn_delta_std * 1000 == pytest.approx(0.29, abs=0.005)
    rank = result["random_features"].set_index(["selection", "retrieval"])
    assert rank.loc[("Per-case sweep", "random"), "cases"] == 198
    assert rank.loc[("Per-case sweep", "random"), "region_delta_mean"] * 1000 == pytest.approx(9.20, abs=0.005)
    judged = result["feature_judgments"].set_index(["cases", "selector"])
    assert judged.loc[("held_out", "contrastive"), "change_shown_mean"] * 100 == pytest.approx(47.7, abs=0.05)
    for table, method, expected in [
        ("mask", "SAM2.1 Contrastive", 18.36),
        ("sampling", "Random positive 64 Contrastive", 7.82),
        ("temporal", "All steps (1-20)", 15.44),
        ("retrieval", "RIEBench Top1 Signed", 5.44),
        ("control", "ac_late", 4.34),
        ("evidence_count", "Weighted minus uniform", 2.62),
    ]:
        assert result[table].set_index("method").loc[method, "region_delta_mean"] * 1000 == pytest.approx(
            expected, abs=0.005
        )


def test_replay_keeps_timing_and_mask_arms_separate():
    teacher = requests("temporal")
    assert teacher.image_key.nunique() == len(teacher) == 2400
    assert set(teacher[teacher.schedule == "late_window"].rho) == {0.5}
    assert set(requests("visual").mask_id) == {"sam3", "sam2", "none", "none_norm_matched"}
    assert -1 in requests("retrieval").direction_sign.values


@pytest.mark.parametrize(("file", "summarize"), [("calibration", calibration), ("rank", ranks)])
def test_sweeps_with_split_columns_match_compact_scores(file, summarize):
    split = pd.read_csv(DATA / "calibration_test_split.csv")
    scores = pd.read_parquet(DATA / f"{file}.parquet")
    fresh = scores.merge(split, on="case_id", validate="many_to_one")
    fresh["fold"] = (fresh.half == "test").astype(int)
    pd.testing.assert_frame_equal(summarize(fresh, split), summarize(scores, split))
