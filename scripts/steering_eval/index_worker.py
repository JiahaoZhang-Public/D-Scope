"""Matched visual-evidence ablations using native crop and encoder semantics."""

from __future__ import annotations

import numpy as np
import torch


def pooled_index(
    e: dict[str, torch.Tensor],
    patches: dict[str, torch.Tensor],
    count: int,
    *,
    uniform: bool = False,
    common: torch.Tensor | None = None,
    random: bool = False,
) -> dict[str, torch.Tensor]:
    prefix = "random_" if random else ""
    scores = e[prefix + "activations"][:, :count]
    ids = e[prefix + "image_ids"][:, :count].long() * 1024 + e[prefix + "token_ids"][:, :count].long()
    eligible = (scores > 0).all(dim=1)
    if common is not None:
        eligible &= common
    positions = torch.nonzero(eligible).flatten()
    outputs = []
    keys = patches["keys"].numpy()
    for start in range(0, len(positions), 128):
        selected = positions[start : start + 128]
        target = ids[selected].numpy()
        offsets = np.searchsorted(keys, target)
        assert np.array_equal(keys[offsets], target)
        vectors = patches["embeddings"][torch.from_numpy(offsets)].float()
        vectors = torch.nn.functional.normalize(vectors, dim=-1)
        weights = torch.ones_like(scores[selected]) if uniform else scores[selected].clamp_min(0)
        centroids = (vectors * (weights / weights.sum(1, keepdim=True)).unsqueeze(-1)).sum(1)
        outputs.append(torch.nn.functional.normalize(centroids, dim=-1).half())
    if not outputs:
        raise RuntimeError("No eligible features in index")
    return {"feature_ids": e["feature_ids"][positions].long(), "embeddings": torch.cat(outputs)}
