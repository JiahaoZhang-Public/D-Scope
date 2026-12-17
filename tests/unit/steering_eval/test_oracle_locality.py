from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scripts.steering_eval.oracle_locality import locality, select_cases


def test_local_edit_has_no_outside_change_and_uniform_edit_matches_outside_area() -> None:
    source = np.zeros((10, 10, 3), dtype=np.float32)
    outside = np.ones((10, 10), dtype=bool)
    outside[:5] = False
    local = source.copy()
    local[:5] = 0.5
    measured = locality(source, local, outside)
    assert measured["outside_change_share"] == 0
    assert measured["outside_changed_fraction"] == 0
    assert measured["inside_changed_fraction"] == 1
    assert measured["mse_out_recomputed"] == 0
    uniform = source + 0.5
    measured = locality(source, uniform, outside)
    assert measured["outside_change_share"] == pytest.approx(measured["outside_area"]) == pytest.approx(0.5)
    assert measured["mse_out_recomputed"] == pytest.approx(0.25)
    assert np.isnan(locality(source, source, outside)["outside_change_share"])


def test_selection_takes_the_stratum_median_gap_among_eligible_seed_zero_cases() -> None:
    rows = []
    for i, gap in enumerate([0.1, 0.2, 0.3, 0.9, 1.0]):
        rows.append(
            {
                "case_id": f"c{i}",
                "seed": 0,
                "topic": "color",
                "difficulty": "under-specified",
                "dense_rho": 0.4,
                "prompt_clip_delta": 0.1,
                "dense_clip_delta": 0.1,
                "prompt_outside_area": 0.8,
                "prompt_lpips_out": 0.1 + gap,
                "dense_lpips_out": 0.1,
            }
        )
    ineligible = [
        {**rows[1], "case_id": "strong", "dense_rho": 1.0},
        {**rows[1], "case_id": "fails", "dense_clip_delta": -0.01},
        {**rows[1], "case_id": "full-mask", "prompt_outside_area": 0.1},
        {**rows[1], "case_id": "seed1", "seed": 1},
    ]
    selected = select_cases(pd.DataFrame(rows + ineligible))
    assert selected["case_id"].tolist() == ["c2"]  # the median gap, not the largest one
    assert selected["stratum_eligible"].tolist() == [5]
