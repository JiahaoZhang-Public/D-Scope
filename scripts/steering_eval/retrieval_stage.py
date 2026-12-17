"""Frozen visual/text retrieval, diagnostics and matched downstream requests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scripts.steering_eval.common import (
    write_table,
)


def retrieve(index: dict[str, torch.Tensor], q: torch.Tensor) -> dict[str, torch.Tensor]:
    ids = index["feature_ids"].long().cuda()
    vectors = index.get("embeddings", index.get("visual_embeddings"))
    assert vectors is not None
    scores = torch.nn.functional.normalize(q.cuda().float(), dim=1) @ vectors.cuda().float().T
    best = scores.max(1).values
    close = torch.isclose(scores, best[:, None], atol=1e-8, rtol=1e-7)
    chosen = torch.where(close, ids[None, :], torch.iinfo(torch.long).max).min(1).values
    top = torch.topk(scores, min(10, len(ids)), dim=1)
    return {
        "feature_id": chosen.cpu(),
        "score": best.cpu(),
        "margin": (top.values[:, 0] - top.values[:, 1]).cpu(),
        "top10": ids[top.indices].cpu(),
        "scores": scores.cpu(),
    }


def exclude_features(index: dict[str, torch.Tensor], excluded: set[int]) -> dict[str, torch.Tensor]:
    keep = ~torch.isin(index["feature_ids"], torch.tensor(sorted(excluded), dtype=torch.long))
    return {key: value[keep] for key, value in index.items()}


def sample_features(feature_ids: torch.Tensor, excluded: set[int], count: int) -> torch.Tensor:
    """Sample uniformly by rejection, keeping each previously allowed draw unchanged."""
    rng = np.random.default_rng(20261108)
    ids = feature_ids.numpy()
    chosen = rng.choice(ids, count, replace=True)
    rejected = np.isin(chosen, list(excluded))
    allowed = ids[~np.isin(ids, list(excluded))]
    chosen[rejected] = rng.choice(allowed, int(rejected.sum()), replace=True)
    return torch.from_numpy(chosen)


def write_diagnostics(root: Path, stage: str, frame: pd.DataFrame) -> None:
    write_table(root / "diagnostics" / f"{stage}.parquet", frame)
    paired = frame.pivot(index=["variant", "case_id"], columns="strategy", values="feature_id")
    paired["agreement"] = paired["direct"] == paired["contrastive"]
    paired.groupby("variant")["agreement"].agg(["mean", "count"]).to_csv(
        root / "results" / f"direct_contrastive_agreement_{stage}.csv"
    )
