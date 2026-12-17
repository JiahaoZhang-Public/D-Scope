"""Freeze the random and the last-ranked direct and contrastive features of mean-center TopK for every case.

    python -m scripts.steering_eval.derive_rank_features --index MANIFEST.json  \
        [--device cuda] [--output scripts/steering_eval/data/rank_features.csv]

Retrieval scores every indexed feature by the cosine of its visual centroid with the case's direct or contrastive
query (``dscope.retrieval``); the top-1 feature has the highest score, ties going to the lowest feature ID. The
last-ranked feature has the lowest score, with the same tie rule. The script recomputes every top-1 feature and
stops unless all of them equal ``data/top1_features.csv``.

The random feature is the retrieval-baseline draw: one feature per benchmark case, in benchmark order, drawn
uniformly by rejection from the indexed features with ``retrieval_stage.sample_features`` (fixed generator seed).
The paper excludes feature 14251 from this pool. The draws of
the retrieval-baseline cases must equal ``data/random_features.csv``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from dscope.bench.schema import load_cases
from dscope.index.index import FeatureIndex
from dscope.retrieval.match import retrieve_embedding
from dscope.retrieval.query import feature_query, feature_query_embeddings
from dscope.retrieval.text import SiglipTextEncoder
from scripts.steering_eval.common import BASE_UNIT, SIGLIP, SIGLIP_REVISION, SOURCE
from scripts.steering_eval.retrieval_stage import sample_features

DATA_DIR = Path(__file__).resolve().parent / "data"
OUTPUT = DATA_DIR / "rank_features.csv"


def last_ranked(scores: torch.Tensor, feature_ids: torch.Tensor) -> tuple[int, float, float]:
    """Lowest-scoring feature (ties to the lowest ID), its score and its gap to the next-lowest score."""
    worst = scores.min()
    tied = torch.nonzero(torch.isclose(scores, worst, atol=1e-8, rtol=1e-7)).reshape(-1)
    row = tied[torch.argmin(feature_ids[tied])]
    gap = float(torch.topk(scores, 2, largest=False).values[1] - worst)
    return int(feature_ids[row]), float(scores[row]), gap


def derive(index: FeatureIndex, pool: set[int], device: str) -> pd.DataFrame:
    cases = load_cases(SOURCE / "benchmarks/fsgs/benchmark.jsonl")
    frozen = pd.read_csv(DATA_DIR / "top1_features.csv")
    frozen = frozen[frozen["unit"] == BASE_UNIT].set_index(["retrieval", "case_id"])["feature_id"]
    encoder = SiglipTextEncoder(model_id=SIGLIP, revision=SIGLIP_REVISION, device=device, local_files_only=False)
    rows = []
    for strategy in ("direct", "contrastive"):
        embeddings = feature_query_embeddings(cases, strategy, encoder)
        mismatched = []
        for case in cases:
            query = feature_query(case, strategy)
            top = retrieve_embedding(index, query, embeddings[query])
            if top.feature_id != int(frozen[(strategy, case.case_id)]):
                mismatched.append(case.case_id)
            vector = embeddings[query].detach().float().cpu().reshape(-1)
            scores = index.embeddings @ (vector / vector.norm().clamp_min(1e-12))
            feature, score, gap = last_ranked(scores, index.feature_ids)
            rows.append(
                {
                    "unit": BASE_UNIT,
                    "retrieval": f"{strategy}_last",
                    "case_id": case.case_id,
                    "feature_id": feature,
                    "score": score,
                    "top1_feature_id": top.feature_id,
                    "top1_score": top.score,
                    "gap_to_next": gap,
                }
            )
        if mismatched:
            raise AssertionError(f"{strategy}: recomputed top-1 differs from top1_features.csv for {mismatched[:5]}")
    excluded = set(index.feature_ids.tolist()) - pool
    if pool - set(index.feature_ids.tolist()):
        raise ValueError("the pool lists features that are not in the index")
    draws = sample_features(index.feature_ids, excluded, len(cases)).tolist()
    for case, feature in zip(cases, draws, strict=True):
        rows.append({"unit": BASE_UNIT, "retrieval": "random", "case_id": case.case_id, "feature_id": int(feature)})
    table = pd.DataFrame(rows)
    earlier = pd.read_csv(DATA_DIR / "random_features.csv")
    drawn = table[table["retrieval"] == "random"].set_index("case_id")["feature_id"]
    if not (earlier.set_index("case_id")["feature_id"] == drawn.loc[earlier["case_id"]].to_numpy()).all():
        raise AssertionError("the random draw differs from random_features.csv")
    if drawn.isin(excluded).any():
        raise AssertionError("a random feature is outside the pool")
    return table


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", type=Path, required=True, help="the unit's feature-index manifest.json")
    parser.add_argument("--pool", type=Path, help="Optional annotation JSONL for a different random pool")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    index = FeatureIndex.load(args.index, expected_unit_id=BASE_UNIT)
    pool = set(index.feature_ids.tolist()) - {14251}
    if args.pool:
        pool = {int(json.loads(line)["feature_id"]) for line in args.pool.read_text().splitlines() if line.strip()}
    table = derive(index, pool, args.device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output, index=False)
    summary = table.groupby("retrieval")["feature_id"].agg(["size", "nunique"])
    print(summary.to_string(), flush=True)
    print(f"{len(table)} rows -> {args.output}", flush=True)


if __name__ == "__main__":
    main()
