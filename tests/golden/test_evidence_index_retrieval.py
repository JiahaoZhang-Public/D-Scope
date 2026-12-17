"""Golden equivalence for the ``evidence_index_retrieval`` group (``dscope.evidence``, ``.index``, ``.retrieval``).

Every case in ``golden.ids("evidence_index_retrieval/")`` has a runner below
that feeds the case inputs verbatim to the ported code and compares with
``golden.check``.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from golden_evidence_support import PixelBlockEncoder, hashed_text_embedding, pixel_encoder_mapping
from golden_support import GoldenCase, GoldenStore
from PIL import Image
from safetensors.torch import load_file

from dscope.evidence.catalog import make_feature_card, rank_top_evidence, visual_centroids
from dscope.evidence.patches import crop_token_patch, infer_square_grid
from dscope.evidence.tracking import FeatureTopTracker, stable_top_evidence
from dscope.index import build
from dscope.index.build import activation_weighted_centroids, build_feature_index
from dscope.index.index import FeatureIndex
from dscope.retrieval.match import retrieve, retrieve_embedding
from dscope.retrieval.query import ConceptQuery, RetrievalStrategy, feature_query, feature_query_embeddings
from dscope.retrieval.text import extract_text_embedding
from dscope.sae.checkpoint import save_checkpoint
from dscope.sae.factory import build_sae_from_config, load_sae_config
from dscope.sae.normalize import ActivationNormalizer

GROUP = "evidence_index_retrieval/"
CASE_IDS = GoldenStore(Path(__file__).resolve().parent / "fixtures").ids(GROUP)
QUERY_DIM = 16

Runner = Callable[[GoldenStore, GoldenCase, Path, pytest.MonkeyPatch], None]


def _tracking(golden: GoldenStore, case: GoldenCase, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    inputs = case.inputs()
    tracker = FeatureTopTracker(
        n_features=int(case.params["n_features"]), top_units=int(case.params["top_units"]), device=torch.device("cpu")
    )
    for index in range(int(case.params["chunks"])):
        tracker.update(
            inputs[f"chunk{index}.acts"],
            sample_indices=inputs[f"chunk{index}.sample_indices"],
            token_indices=inputs[f"chunk{index}.token_indices"],
        )
    snapshot = tracker.snapshot()
    max_features, min_units = (int(value) for value in case.params["select"])
    outputs: dict[str, torch.Tensor] = {}
    for label, units in (
        ("snapshot", snapshot),
        ("prefix5", snapshot.take_prefix(5)),
        ("select10", snapshot.select_features(max_features=max_features, min_units=min_units)),
    ):
        for field in (
            "feature_indices",
            "values",
            "sample_indices",
            "token_indices",
            "feature_mass",
            "activation_count",
        ):
            outputs[f"{label}.{field}"] = getattr(units, field)
    golden.check(case, outputs, file="outputs.safetensors")
    golden.check(case, {"token_count": snapshot.token_count}, file="outputs.json")


def _patches(golden: GoldenStore, case: GoldenCase, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with Image.open(case.path("inputs/image.png")) as source:
        image = source.convert("RGB")
    outputs: dict[str, torch.Tensor] = {}
    sizes: dict[str, Any] = {}
    for grid in case.params["grids"]:
        grid_shape = (int(grid[0]), int(grid[1]))
        count = grid_shape[0] * grid_shape[1]
        for token in (0, count // 2 + 1, count - 1):
            for scale in case.params["scales"]:
                crop = crop_token_patch(image, token, grid_shape=grid_shape, crop_scale=float(scale))
                key = f"grid{grid_shape[0]}x{grid_shape[1]}.token{token}.scale{float(scale)}"
                outputs[key] = torch.from_numpy(np.asarray(crop.convert("RGB"), dtype=np.uint8).copy())
                sizes[key] = [crop.width, crop.height]
    grids: dict[str, Any] = {}
    for count in (1024, 4096, 16, 30):
        try:
            grids[str(count)] = list(infer_square_grid(count))
        except ValueError as exc:
            grids[str(count)] = {"error": type(exc).__name__}
    golden.check(case, outputs, file="outputs.safetensors")
    golden.check(case, {"sizes": sizes, "infer_square_grid": grids}, file="outputs.json")


def _evidence_and_centroids(
    golden: GoldenStore, case: GoldenCase, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    inputs = case.inputs()
    top_units = int(case.params["top_units"])
    eligible, scores, images, selected_tokens = stable_top_evidence(
        inputs["maxima"], inputs["token_indices"], top_units=top_units
    )
    rank_scores, rank_images, rank_tokens, positive_counts = rank_top_evidence(
        inputs["maxima"], inputs["token_indices"], top_units=top_units
    )
    mean, weighted = visual_centroids(inputs["flat_embeddings"], inputs["flat_activations"])
    card_params = case.params["card"]
    crops = []
    for index in range(int(card_params["crops"])):
        with Image.open(case.path(f"inputs/crop{index:02d}.png")) as crop:
            crops.append(crop.convert("RGB"))
    card = make_feature_card(crops, columns=int(card_params["columns"]), rows=int(card_params["rows"]))
    golden.check(
        case,
        {
            "stable.eligible": eligible,
            "stable.scores": scores,
            "stable.images": images,
            "stable.tokens": selected_tokens,
            "rank.scores": rank_scores,
            "rank.images": rank_images,
            "rank.tokens": rank_tokens,
            "rank.positive_counts": positive_counts,
            "centroid": activation_weighted_centroids(inputs["embeddings"], inputs["activations"]),
            "visual_centroids.mean": mean,
            "visual_centroids.weighted": weighted,
            "card": torch.from_numpy(np.asarray(card, dtype=np.uint8).copy()),
        },
    )


def _build_index(golden: GoldenStore, case: GoldenCase, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    tensors = case.inputs("inputs.safetensors")
    configs = case.inputs("inputs.json")
    sae = build_sae_from_config(load_sae_config(configs["sae_config"]))
    sae.load_state_dict({key.removeprefix("sae."): value for key, value in tensors.items() if key.startswith("sae.")})
    normalizer = ActivationNormalizer.from_state_dict(
        {
            **configs["normalizer_scalars"],
            **{
                key.removeprefix("normalizer."): value
                for key, value in tensors.items()
                if key.startswith("normalizer.")
            },
        }
    )
    assert normalizer.config.as_dict() == configs["normalizer_config"]
    checkpoint = tmp_path / "checkpoint.pt"
    save_checkpoint(checkpoint, sae=sae, normalizer=normalizer, metadata={"unit_id": "toy_unit"}, trainer_state={})
    assert case.params["encoder_config"] == pixel_encoder_mapping()
    monkeypatch.setattr(build, "build_visual_encoder", lambda config: PixelBlockEncoder(config.name))
    output_dir = tmp_path / "index"

    from dscope.hub.digest import sha256_file

    manifest = build_feature_index(
        cache_manifest_path=case.path("inputs/cache/manifest.json"),
        unit_id="toy_unit",
        checkpoint_path=checkpoint,
        expected_checkpoint_sha256=sha256_file(checkpoint),
        output_dir=output_dir,
        encoder_config=case.params["encoder_config"],
        top_units=int(case.params["top_units"]),
        crop_scale=float(case.params["crop_scale"]),
        device="cpu",
        sae_batch_tokens=int(case.params["sae_batch_tokens"]),
        feature_batch_size=int(case.params["feature_batch_size"]),
    )
    loaded = FeatureIndex.load(output_dir / "manifest.json", expected_unit_id="toy_unit")
    matches = {}
    for text in ("red dress", "wooden table", "striped shirt"):
        match = retrieve_embedding(loaded, text, hashed_text_embedding(text, loaded.embeddings.shape[1]))
        matches[text] = {"feature_id": match.feature_id, "score": match.score}
    # The checkpoint bytes differ from the generator's, so both digests are placeholders in the fixture.
    manifest = json.loads(json.dumps(manifest))
    manifest["checkpoint_sha256"] = "<checkpoint_sha256>"
    complete = json.loads((output_dir / "COMPLETE.json").read_text(encoding="utf-8"))
    complete["manifest_sha256"] = "<manifest_sha256>"
    golden.check(case, load_file(str(output_dir / "index.safetensors")), file="outputs.safetensors")
    golden.check(
        case,
        {
            "manifest": manifest,
            "complete": complete,
            "retrieval": matches,
            "loaded": {
                "evidence_count": loaded.evidence_count,
                "embedding_variant": loaded.embedding_variant,
                "feature_count": int(loaded.feature_ids.numel()),
            },
        },
        file="outputs.json",
    )


def _cases_from_queries(case: GoldenCase) -> list[ConceptQuery]:
    """Rebuild the benchmark cases' concept fields (not stored as inputs) from their recorded query labels."""
    strategies = case.outputs("outputs.json")["strategies"]
    direct, contrastive = strategies["direct"]["case_queries"], strategies["contrastive"]["case_queries"]
    cases = []
    for case_id in case.params["cases"]:
        target = direct[case_id]
        label = contrastive[case_id]
        assert label.startswith(f"{target} - "), (case_id, label)
        cases.append(ConceptQuery(target_concept=target, source_conflict_concept=label[len(target) + 3 :]))
    return cases


def _retrieval(golden: GoldenStore, case: GoldenCase, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    index = FeatureIndex.load(case.path("inputs/index/manifest.json"), expected_unit_id="toy_unit")
    cases = _cases_from_queries(case)
    case_ids = [str(value) for value in case.params["cases"]]

    def encode(text: str) -> torch.Tensor:
        return hashed_text_embedding(text, QUERY_DIM)

    tables: dict[str, Any] = {}
    tensors: dict[str, torch.Tensor] = {}
    strategies: tuple[RetrievalStrategy, ...] = ("direct", "contrastive")
    for strategy in strategies:
        queries = feature_query_embeddings(cases, strategy, encode)
        rows = {}
        for query, embedding in sorted(queries.items()):
            match = retrieve_embedding(index, query, embedding)
            normalized = embedding / embedding.norm().clamp_min(1e-12)
            tensors[f"{strategy}/{query}/query_embedding"] = embedding
            tensors[f"{strategy}/{query}/scores"] = index.embeddings @ normalized
            rows[query] = {
                "feature_id": match.feature_id,
                "score": match.score,
                "query": match.query,
                "index_sha256": match.index_sha256,
            }
        tables[strategy] = {
            "case_queries": {
                case_id: feature_query(item, strategy) for case_id, item in zip(case_ids, cases, strict=True)
            },
            "matches": rows,
        }
    # The generator's tie query was 3x the float64 row 5 before float16 storage; rows 5 and 17 are
    # identical in the stored index, so 3x the stored row is the same tie.
    tie_query = index.embeddings[5] * 3.0
    tie = retrieve_embedding(index, "tie", tie_query)
    via_encoder = retrieve(index, "  red dress  ", encode)
    errors: dict[str, str | None] = {}
    calls: dict[str, Callable[[], object]] = {
        "empty_query": lambda: retrieve_embedding(index, "  ", tie_query),
        "wrong_dim": lambda: retrieve_embedding(index, "q", torch.ones(QUERY_DIM + 1)),
        "zero_contrastive": lambda: feature_query_embeddings(cases[:1], "contrastive", lambda _text: torch.ones(4)),
    }
    for label, call in calls.items():
        try:
            call()
            errors[label] = None
        except ValueError as exc:
            errors[label] = str(exc)
    base = torch.arange(6.0).reshape(2, 3)
    extracted = {
        "tensor": extract_text_embedding(base),
        "text_embeds": extract_text_embedding(SimpleNamespace(text_embeds=base + 1)),
        "pooler_output": extract_text_embedding(SimpleNamespace(pooler_output=base + 2)),
        "last_hidden_state_mean": extract_text_embedding(
            SimpleNamespace(last_hidden_state=torch.stack([base, base * 2], 1))
        ),
        "tuple": extract_text_embedding((torch.zeros(3), base + 3)),
    }
    golden.check(case, {**tensors, **{f"extract/{k}": v for k, v in extracted.items()}}, file="outputs.safetensors")
    golden.check(
        case,
        {
            "strategies": tables,
            "tie": {
                "feature_id": tie.feature_id,
                "tied_feature_ids": [int(index.feature_ids[5]), int(index.feature_ids[17])],
            },
            "retrieve_with_encoder": {"feature_id": via_encoder.feature_id, "query": via_encoder.query},
            "errors": errors,
            "index": {
                "manifest_sha256": index.manifest_sha256,
                "evidence_count": index.evidence_count,
                "embedding_variant": index.embedding_variant,
            },
        },
        file="outputs.json",
    )


RUNNERS: dict[str, Runner] = {
    "evidence_index_retrieval/tracking/feature_top_tracker": _tracking,
    "evidence_index_retrieval/patches/crop_token_patch": _patches,
    "evidence_index_retrieval/index/evidence_and_centroids": _evidence_and_centroids,
    "evidence_index_retrieval/index/build_feature_index_fake_encoder": _build_index,
    "evidence_index_retrieval/retrieval/direct_and_contrastive": _retrieval,
}


def test_every_case_has_a_runner(golden: GoldenStore) -> None:
    assert set(golden.ids(GROUP)) == set(RUNNERS)


@pytest.mark.parametrize("case_id", CASE_IDS)
def test_evidence_index_retrieval_case(
    golden: GoldenStore, case_id: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    RUNNERS[case_id](golden, golden.case(case_id), tmp_path, monkeypatch)
