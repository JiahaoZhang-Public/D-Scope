from __future__ import annotations

import pandas as pd
from scripts.steering_eval.multi_edit import condition_name, conditions, select


def test_conditions_cover_source_each_edit_alone_and_every_combination() -> None:
    grid = conditions([0.2, 0.5])
    assert grid[0] == (0.0, 0.0)
    assert grid[1:5] == [(0.2, 0.0), (0.5, 0.0), (0.0, 0.2), (0.0, 0.5)]
    assert grid[5:] == [(0.2, 0.2), (0.2, 0.5), (0.5, 0.2), (0.5, 0.5)]
    assert len(set(map(condition_name, grid))) == len(grid)
    assert condition_name((0.3, 0.0)) == "r0p3_0"


def test_selection_takes_the_weakest_combination_at_which_both_edits_register() -> None:
    def row(r1: float, r2: float, s1: float, s2: float, c1: float, c2: float, lp: float, seed: int = 0) -> dict:
        return {
            "case_id": "red-floral-dress",
            "kind": "one-region",
            "seed": seed,
            "rho_1": r1,
            "rho_2": r2,
            "siglip_1": s1,
            "siglip_2": s2,
            "clip_1": c1,
            "clip_2": c2,
            "lpips_out": lp,
        }

    frame = pd.DataFrame(
        [
            row(0.1, 0.0, 0.9, 0.9, 0.1, 0.1, 0.1),  # an edit alone is never selected
            row(0.1, 0.1, 0.03, 0.01, 0.1, 0.1, 0.1),  # edit 2 does not register
            row(0.2, 0.3, 0.03, 0.03, 0.1, 0.1, 0.3),
            row(0.3, 0.2, 0.03, 0.03, 0.1, 0.1, 0.2),  # same total strength, lower LPIPS-out wins
            row(0.5, 0.5, 0.09, 0.09, 0.1, 0.1, 0.1),  # stronger gains, but not the weakest sufficient pair
            row(0.2, 0.2, 0.05, 0.01, 0.1, 0.1, 0.1, seed=1),
            row(0.4, 0.4, 0.05, 0.04, 0.1, 0.005, 0.1, seed=1),  # CLIP-L does not register: still a failure
        ]
    )
    chosen = select(frame).set_index("seed")
    assert (chosen.loc[0, "rho_1"], chosen.loc[0, "rho_2"]) == (0.3, 0.2)
    assert bool(chosen.loc[0, "success"]) and not bool(chosen.loc[1, "success"])
    assert (chosen.loc[1, "rho_1"], chosen.loc[1, "rho_2"]) == (0.4, 0.4)  # failures report the largest weaker gain
