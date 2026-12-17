"""Strength selection for Attribute Control and masked FluxSpace."""

from __future__ import annotations

import numpy as np
import pandas as pd

METRICS = ["region_delta", "clip_delta", "lpips_out", "mse_out"]
LABELS = {
    "dscope": "D-Scope (contrastive top-1 feature, masked)",
    "ac_all": "Attribute Control, learning-free (both steps)",
    "ac_late": "Attribute Control, learning-free (step 2 only)",
    "prompt_rewrite": "Oracle Prompt",
    "dense": "Oracle Dense (best of sweep)",
}


def seed_summary(frame: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Mean and sample SD over seeds of per-seed case means, with the seed values and counts."""
    per_seed = frame.groupby([*keys, "seed"])[METRICS].mean()
    counts = frame.groupby([*keys, "seed"]).size().rename("n")
    rows = []
    for key, group in per_seed.groupby(level=list(range(len(keys)))):
        key = key if isinstance(key, tuple) else (key,)
        row = dict(zip(keys, key, strict=True))
        seeds = group.index.get_level_values("seed").tolist()
        row["seeds"] = " ".join(map(str, seeds))
        row["n_per_seed"] = " ".join(str(int(counts.loc[(*key, s)])) for s in seeds)
        for metric in METRICS:
            values = group[metric].to_numpy()
            row[f"{metric}_mean"] = float(values.mean())
            row[f"{metric}_sd"] = float(values.std(ddof=1)) if len(values) > 1 else float("nan")
            row[f"{metric}_seeds"] = " ".join(f"{v:.6f}" for v in values)
        rows.append(row)
    return pd.DataFrame(rows)


def best_of_sweep(frame: pd.DataFrame) -> pd.DataFrame:
    ordered = frame.sort_values(
        ["method", "case_id", "seed", "region_delta", "lpips_out", "strength"],
        ascending=[True, True, True, False, True, True],
    )
    return ordered.groupby(["method", "case_id", "seed"], sort=True).head(1).reset_index(drop=True)


def heldout(frame: pd.DataFrame, folds: dict[str, int]) -> tuple[pd.DataFrame, pd.DataFrame]:
    frame = frame.assign(fold=frame["target_id"].map(folds))
    chosen, rows = [], []
    for method, group in frame.groupby("method"):
        for fold in (0, 1):
            calibration = group[group["fold"] != fold].groupby("strength")["region_delta"].mean()
            strength = float(calibration.idxmax())
            chosen.append({"method": method, "held_out_fold": fold, "strength": strength})
            rows.append(group[(group["fold"] == fold) & np.isclose(group["strength"], strength)])
    return pd.concat(rows, ignore_index=True), pd.DataFrame(chosen)


def paired(frame: pd.DataFrame, left: str, right: str) -> dict[str, float | str]:
    """Within-seed mean of case-matched ``left - right`` differences, then mean and SD over seeds."""
    a = frame[frame["method"] == left].set_index(["case_id", "seed"])[METRICS]
    b = frame[frame["method"] == right].set_index(["case_id", "seed"])[METRICS]
    joined = a.join(b, lsuffix="_l", rsuffix="_r", how="inner")
    out: dict[str, float | str] = {"left": left, "right": right, "pairs": len(joined)}
    for metric in METRICS:
        diff = (joined[f"{metric}_l"] - joined[f"{metric}_r"]).groupby(level="seed").mean()
        out[f"{metric}_diff_mean"] = float(diff.mean())
        out[f"{metric}_diff_sd"] = float(diff.std(ddof=1))
        out[f"{metric}_diff_seeds"] = " ".join(f"{v:.6f}" for v in diff)
    return out
