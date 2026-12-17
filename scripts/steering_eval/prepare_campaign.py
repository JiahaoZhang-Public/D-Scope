"""Choose strengths per case or on the opposite concept fold."""

from __future__ import annotations

import numpy as np
import pandas as pd


def select_conditions(frame: pd.DataFrame, folds: dict[str, int]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    valid = (
        frame["error"].isna()
        & frame["mask_valid"]
        & frame["active_mask"]
        & np.isfinite(frame["region_delta"])
        & np.isfinite(frame["lpips_out"])
    )
    data = frame[valid].copy()
    data["fold"] = data["target_id"].map(folds)
    best = data.sort_values(["region_delta", "lpips_out", "rho"], ascending=[False, True, True]).drop_duplicates(
        ["method", "case_id", "seed"]
    )
    best = best.assign(selection="historical_per_case")
    selected = []
    strengths = []
    for held_out in (0, 1):
        training = data[data["fold"] != held_out]
        means = (
            training.groupby(["method", "rho", "target_id", "seed"])[["region_delta", "lpips_out"]]
            .mean()
            .groupby(["method", "rho"])
            .mean()
            .reset_index()
        )
        chosen = means.sort_values(["region_delta", "lpips_out", "rho"], ascending=[False, True, True]).drop_duplicates(
            "method"
        )
        strengths.append(chosen[["method", "rho"]].assign(held_out_fold=held_out))
        selected.append(
            data[data["fold"] == held_out]
            .merge(chosen[["method", "rho"]], on=["method", "rho"])
            .assign(selection="heldout_global")
        )
    return best, pd.concat(selected, ignore_index=True), pd.concat(strengths, ignore_index=True)
