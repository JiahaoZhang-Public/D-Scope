"""Three-seed summaries and coverage for the extended experiments."""

from __future__ import annotations

import numpy as np
import pandas as pd

from scripts.steering_eval.extension_math import seed_summary

METRICS = ["region_delta", "clip_delta", "lpips_out", "mse_out", "psnr_out", "clip_h_delta", "dfn_delta"]


def matched_summary(frame: pd.DataFrame, metrics: list[str], groups: list[str]) -> pd.DataFrame:
    output = []
    for metric in metrics:
        if metric not in frame:
            continue
        valid_sets = []
        for _, group in frame.groupby(groups, dropna=False):
            unique = group[["case_id", "seed", metric]].drop_duplicates(["case_id", "seed"])
            complete = unique.dropna().groupby("case_id")["seed"].nunique()
            valid_sets.append(set(complete[complete == 3].index))
        common = set.intersection(*valid_sets) if valid_sets else set()
        copied = frame.copy()
        copied.loc[~copied["case_id"].isin(common), metric] = np.nan
        result = seed_summary(copied, groups, [metric])
        available = frame.groupby([*groups, "seed"], dropna=False)[metric].agg(["mean", "count"]).reset_index()
        for seed in (0, 1, 2):
            values = (
                available[available["seed"] == seed]
                .drop(columns="seed")
                .rename(columns={"mean": f"available_mean_seed_{seed}", "count": f"available_seed_{seed}"})
            )
            result = result.drop(columns=f"available_seed_{seed}").merge(values, on=groups, how="left")
        output.append(result)
    return pd.concat(output, ignore_index=True) if output else pd.DataFrame()


def paired_seed_summary(frame: pd.DataFrame, pairs: list[tuple[str, str]], metrics: list[str]) -> pd.DataFrame:
    output = []
    for candidate, reference in pairs:
        a = frame[frame["method"] == candidate]
        b = frame[frame["method"] == reference]
        if a.empty or b.empty:
            continue
        joined = a.merge(b, on=["case_id", "seed"], suffixes=("_a", "_b"), validate="one_to_one")
        delta = joined[["case_id", "seed"]].copy()
        delta["method"] = candidate + " minus " + reference
        usable = []
        for metric in metrics:
            if metric == "psnr_out" or metric + "_a" not in joined:
                continue
            delta[metric] = joined[metric + "_a"] - joined[metric + "_b"]
            usable.append(metric)
        output.append(seed_summary(delta, ["method"], usable))
    return pd.concat(output, ignore_index=True) if output else pd.DataFrame()
