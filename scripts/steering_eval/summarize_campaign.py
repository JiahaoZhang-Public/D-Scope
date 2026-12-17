"""Rolling tables and concept-clustered uncertainty, with explicit coverage."""

from __future__ import annotations

import numpy as np
import pandas as pd

METRICS = ["region_delta", "clip_delta", "lpips_out", "mse_out", "psnr_out"]


def cluster_interval(frame: pd.DataFrame, metric: str, draws: int = 2000) -> tuple[float, float]:
    clean = frame[np.isfinite(frame[metric])]
    if clean.empty:
        return float("nan"), float("nan")
    groups = clean.groupby("target_id")[metric].agg(["sum", "count"])
    rng = np.random.default_rng(20261108)
    samples = rng.integers(len(groups), size=(draws, len(groups)))
    values = groups["sum"].to_numpy()[samples].sum(1) / groups["count"].to_numpy()[samples].sum(1)
    low, high = np.quantile(values, [0.025, 0.975])
    return float(low), float(high)


def vlm_summary(frame: pd.DataFrame, final: bool) -> pd.DataFrame:
    keys = ["selection", "method", "judge"]
    metrics = ["target_success_rate", "object_preservation", "outside_preservation"]
    table = frame.groupby(keys).agg(judged_images=("image_key", "size"), valid_mask_images=("active_mask", "sum"))
    valid = frame[frame["active_mask"]].groupby(keys)
    table = table.join(valid[metrics].mean())
    if final:
        for key, group in valid:
            for metric in metrics:
                low, high = cluster_interval(group, metric)
                table.loc[key, metric + "_ci_low"] = low
                table.loc[key, metric + "_ci_high"] = high
    return table
