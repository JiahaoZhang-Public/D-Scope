"""Golden equivalence for the model-backed ``models_text`` group (SigLIP 2 text embeddings, ``dscope.retrieval``).

Needs CUDA and SigLIP 2 at the pinned revision in the local Hugging Face cache;
the encoder is loaded with ``local_files_only=True``, as the generator did. Each
case in ``golden.ids("models_text/")`` has a runner below.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch
from golden_support import GoldenCase, GoldenStore

from dscope.retrieval.query import ConceptQuery, RetrievalStrategy, feature_query, feature_query_embeddings
from dscope.retrieval.text import SiglipTextEncoder

GROUP = "models_text/"
CASE_IDS = GoldenStore(Path(__file__).resolve().parent / "fixtures").ids(GROUP)

Runner = Callable[[GoldenStore, GoldenCase, str], None]


def _load_encoder(case: GoldenCase, device: str) -> SiglipTextEncoder:
    encoder = SiglipTextEncoder(
        model_id=str(case.params["model"]),
        revision=str(case.params["revision"]),
        device=device,
        cache_dir=None,
        local_files_only=True,
    )
    try:
        encoder._load()
    except (OSError, ValueError) as exc:
        pytest.skip(f"{case.params['model']}@{case.params['revision']} is not in the local Hugging Face cache: {exc}")
    return encoder


def _query_cases(case: GoldenCase) -> list[ConceptQuery]:
    """Rebuild the benchmark cases' concept fields (not stored as inputs) from their recorded query labels."""
    queries = case.outputs("outputs.json")["queries"]
    cases = []
    for case_id in case.params["cases"]:
        target, label = queries["direct"][case_id], queries["contrastive"][case_id]
        assert label.startswith(f"{target} - "), (case_id, label)
        cases.append(ConceptQuery(target_concept=target, source_conflict_concept=label[len(target) + 3 :]))
    return cases


def siglip2_queries(golden: GoldenStore, case: GoldenCase, encoder: Any) -> None:
    """Text embeddings, tokenizer ids, and direct / raw-contrastive query embeddings of the recorded texts."""
    # The texts (benchmark targets and bases plus the readout texts) are recorded only as outputs.
    texts = [str(text) for text in case.outputs("outputs.json")["texts"]]
    tensors: dict[str, torch.Tensor] = {}
    tokens: dict[str, Any] = {}
    for text in texts:
        tensors[f"text/{text}"] = encoder(text)
        tokens[text] = encoder._processor(text=[text], padding="max_length", return_tensors="pt")["input_ids"][
            0
        ].tolist()
    cases = _query_cases(case)
    case_ids = [str(value) for value in case.params["cases"]]
    queries: dict[str, Any] = {}
    strategies: tuple[RetrievalStrategy, ...] = ("direct", "contrastive")
    for strategy in strategies:
        for query, embedding in feature_query_embeddings(cases, strategy, encoder).items():
            tensors[f"{strategy}/{query}"] = embedding
        queries[strategy] = {
            case_id: feature_query(item, strategy) for case_id, item in zip(case_ids, cases, strict=True)
        }
    golden.check(case, tensors, file="outputs.safetensors")
    golden.check(
        case,
        {
            "texts": texts,
            "input_ids": tokens,
            "queries": queries,
            "norms": {key: float(value.norm()) for key, value in tensors.items()},
        },
        file="outputs.json",
    )


RUNNERS: dict[str, Runner] = {
    "models_text/siglip2_queries": lambda golden, case, device: siglip2_queries(
        golden, case, _load_encoder(case, device)
    ),
}


def test_every_case_has_a_runner(golden: GoldenStore) -> None:
    assert set(golden.ids(GROUP)) <= set(RUNNERS)


@pytest.mark.gpu
@pytest.mark.parametrize("case_id", CASE_IDS)
def test_models_text_case(golden: GoldenStore, case_id: str, cuda_device: str) -> None:
    RUNNERS[case_id](golden, golden.case(case_id), cuda_device)
