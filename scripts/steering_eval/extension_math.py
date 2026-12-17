"""Numerical definitions for single-feature selection, pooling and seed summaries."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import Tensor


def select_one_feature(source: Tensor, desired: Tensor, allowed: Tensor, *, signed: bool) -> tuple[int, int, float]:
    source, desired = source.float(), desired.float()
    if source.sum() <= 0 or desired.sum() <= 0:
        return -1, 1, 0.0
    gamma = desired / desired.sum() - source / source.sum()
    ids = allowed.long().sort().values
    scores = gamma[ids].abs() if signed else gamma[ids]
    position = int(scores.argmax())
    if float(scores[position]) <= 0:
        return -1, 1, 0.0
    fid = int(ids[position])
    return fid, (-1 if float(gamma[fid]) < 0 else 1), float(gamma[fid])


def timing_steps(name: str, steps: int) -> set[int]:
    if name == "all":
        return set(range(steps))
    if name == "none":
        return set()
    if steps != 20:
        raise ValueError("Timing conditions require the twenty-call teacher")
    return {
        "early": {0},
        "middle": {9},
        "late": {19},
        "early_window": set(range(5)),
        "middle_window": set(range(7, 12)),
        "late_window": set(range(15, 20)),
    }[name]


def pool_one_image(activations: Tensor, embeddings: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Return unnormalized Max1, AllGlobal and AllBalanced contributions [features, dim]."""
    acts = activations.float().clamp_min(0)
    vectors = torch.nn.functional.normalize(embeddings.float(), dim=-1)
    maxima, indices = acts.max(0)
    mass = acts.sum(0)
    total = acts.T @ vectors
    max1 = maxima[:, None] * vectors[indices]
    balanced = total * (maxima / mass.clamp_min(1e-30))[:, None]
    return max1, total, balanced


def common_pool_mask(feature_ids: Tensor, activations: Tensor, fresh_ids: Tensor, allowed_ids: Tensor) -> Tensor:
    """Keep the frozen fresh control intersected with the selector pool."""
    return (activations[:, :64] > 0).all(1) & torch.isin(feature_ids, fresh_ids) & torch.isin(feature_ids, allowed_ids)


def seed_summary(frame: pd.DataFrame, groups: list[str], metrics: list[str]) -> pd.DataFrame:
    """Complete-case means per seed, followed by sample SD over the three means."""
    rows: list[dict[str, Any]] = []
    for key, group in frame.groupby(groups, dropna=False):
        key = key if isinstance(key, tuple) else (key,)
        labels = dict(zip(groups, key, strict=True))
        for metric in metrics:
            pivot = group.pivot(index="case_id", columns="seed", values=metric).reindex(columns=[0, 1, 2])
            good = pivot.dropna()
            means = good.mean(axis=0)
            finite = np.isfinite(means.to_numpy()).all()
            rows.append(
                {
                    **labels,
                    "metric": metric,
                    "common_cases": len(good),
                    "seed_0": means[0],
                    "seed_1": means[1],
                    "seed_2": means[2],
                    "mean": float(means.mean()),
                    "std": float(means.std(ddof=1)) if finite else np.nan,
                    **{f"available_seed_{seed}": int(pivot[seed].notna().sum()) for seed in (0, 1, 2)},
                }
            )
    return pd.DataFrame(rows)
