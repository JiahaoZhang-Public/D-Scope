"""Golden equivalence for the ``evaluate`` group (``dscope.evaluate``).

Every case in ``golden.ids("evaluate/")`` has a runner below that feeds the
case inputs verbatim to the ported code and compares with ``golden.check``.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch
from golden_evidence_support import (
    N_LATENTS,
    PixelBlockEncoder,
    strip_volatile,
    toy_normalizer,
    toy_sae,
    unit_config,
)
from golden_support import GoldenCase, GoldenStore

from dscope.evaluate.coherence import (
    crop_rule_metadata,
    evaluate_semantic_coherence,
    mean_pairwise_cosine,
    select_unique_image_evidence,
    summarize_feature_scores,
)
from dscope.evaluate.metrics import compute_reconstruction_metrics
from dscope.evaluate.reconstruction import evaluate_reconstruction
from dscope.evaluate.report import (
    ReconstructionMoments,
    TopEvidenceTracker,
    UnitRuntime,
    checkpoint_dead_feature_metrics,
    deterministic_feature_sample,
    evaluate_unit_batch,
    model_space_input,
    raw_space_reconstruction,
    sampled_dense_image_maxima,
    sampled_image_maxima,
    semantic_unit_summaries,
    unit_metrics,
)
from dscope.sae.checkpoint import CheckpointBundle
from dscope.train.config import SAEUnitSpec

FAMILIES = ("topk", "jumprelu", "vanilla_l1")
NORMALIZATION_IDS = ("none", "rms", "layernorm_sqrt_d", "mean_center_mean", "mean_center_geometric_median")
CASE_IDS = GoldenStore(Path(__file__).resolve().parent / "fixtures").ids("evaluate/")

Runner = Callable[[GoldenStore, GoldenCase], None]


def _reconstruction(golden: GoldenStore, case: GoldenCase) -> None:
    inputs = case.inputs()
    rows: dict[str, Any] = {}
    tensors: dict[str, torch.Tensor] = {}
    for family in FAMILIES:
        for norm_id in NORMALIZATION_IDS:
            key = f"{family}__{norm_id}"
            sae = toy_sae(inputs, f"{key}/", family)
            normalizer = toy_normalizer(inputs, f"{key}/", norm_id)
            x_eval = inputs[f"{key}/x_eval"]
            model_moments = ReconstructionMoments()
            raw_moments = None if norm_id == "layernorm_sqrt_d" else ReconstructionMoments()
            with torch.no_grad():
                for chunk in torch.split(x_eval, int(case.params["chunk_tokens"])):
                    model_input = model_space_input(normalizer, chunk)
                    output = sae(model_input)
                    model_moments.update(model_input, output.x_hat)
                    raw = raw_space_reconstruction(normalizer, output.x_hat)
                    if raw_moments is not None:
                        assert raw is not None
                        raw_moments.update(chunk.float(), raw)
                    else:
                        rows.setdefault(key, {})["raw_space_reconstruction_is_none"] = raw is None
                full = sae(model_space_input(normalizer, x_eval))
            tensors[f"{key}.x_hat"] = full.x_hat
            rows.setdefault(key, {}).update(
                {
                    "evaluate_reconstruction": evaluate_reconstruction(sae, normalizer, x_eval).as_dict(),  # type: ignore[arg-type]
                    "compute_reconstruction_metrics": compute_reconstruction_metrics(
                        full.x_hat, model_space_input(normalizer, x_eval)
                    ).as_dict(),
                    "model_moments": model_moments.metrics(),
                    "raw_moments": None if raw_moments is None else raw_moments.metrics(),
                }
            )
    golden.check(case, tensors, file="outputs.safetensors")
    golden.check(case, rows, file="outputs.json")


def _sampling(golden: GoldenStore, case: GoldenCase) -> None:
    params = case.params
    # The case has no inputs: the 150 dictionary unit IDs are the keys of the expected table.
    unit_ids = sorted(case.outputs()["samples"])
    assert len(unit_ids) == 150
    assert all(re.fullmatch(r"[a-z0-9_.]+__layer_\d+__[a-z_]+__(topk|jumprelu|vanilla_l1)", unit) for unit in unit_ids)
    samples = {
        unit_id: deterministic_feature_sample(
            unit_id,
            feature_count=int(params["feature_count"]),
            sample_count=int(params["sample_count"]),
            seed=int(params["seed"]),
        )
        for unit_id in unit_ids
    }
    small = {"u": deterministic_feature_sample("u", feature_count=10, sample_count=4, seed=3)}
    golden.check(case, {"samples": samples, "small": small})


def _utilization(golden: GoldenStore, case: GoldenCase) -> None:
    inputs = case.inputs()
    acts, sampled = inputs["acts"], inputs["sampled"]
    images, features = int(case.params["images"]), int(case.params["features"])
    dense = sampled_dense_image_maxima(acts, sampled, image_count=images)
    top_values, top_indices = torch.topk(acts, k=3, dim=-1)
    sparse = sampled_image_maxima(top_indices, top_values, sampled, image_count=images, feature_count=features)
    tracker = TopEvidenceTracker(feature_indices=(7, 2, 5), top_units=2)
    for feature, image, token, value in dense:
        tracker.consider(
            feature_index=feature,
            activation=value,
            sample_index=image,
            token_index=token,
            record={"generated_image_id": f"img{image}", "token_index": token},
        )
    tracker.consider(feature_index=2, activation=0.0, sample_index=9, token_index=0, record={})
    tracker.consider(feature_index=99, activation=5.0, sample_index=9, token_index=0, record={})
    dead = checkpoint_dead_feature_metrics(
        {
            "dead_tracker": {
                "last_active_at": torch.tensor([0, 10, 90, 100, 5]),
                "tokens_seen": 100,
                "examples_until_dead": 60,
            }
        }
    )
    golden.check(
        case,
        {
            "dense": dense,
            "sparse_topk3": sparse,
            "tracker_rows": tracker.rows(unit_id="u", global_offset=100),
            "tracker_eligible": tracker.eligible_feature_count(),
            "dead": dead,
        },
    )


def _semantic(golden: GoldenStore, case: GoldenCase) -> None:
    manifest_rows = case.inputs("inputs.json")["manifest_rows"]
    embeddings = case.inputs("inputs.safetensors")["embeddings"]
    token_grid = tuple(int(value) for value in case.params["token_grid"])
    evidence = {
        "top4": select_unique_image_evidence(manifest_rows, top_units=4),
        "top4_feature_count": select_unique_image_evidence(manifest_rows, top_units=4, feature_count=10),
        "top3_explicit": select_unique_image_evidence(manifest_rows, top_units=3, feature_indices=[8, 3, 5, 1]),
    }
    score_rows, summary = evaluate_semantic_coherence(
        manifest_rows,
        artifact_root=case.path("inputs"),
        token_grid=(token_grid[0], token_grid[1]),
        crop_scale=float(case.params["crop_scale"]),
        encoders={"pixel_block": PixelBlockEncoder()},
        top_units=int(case.params["top_units"]),
        feature_indices=[1, 3, 8, 5],
    )
    golden.check(
        case,
        {
            "evidence": evidence,
            "score_rows": score_rows,
            "summary": summary,
            "pairwise": mean_pairwise_cosine(embeddings, expected_units=4),
            "summaries": {
                "mixed": summarize_feature_scores({0: 0.5, 1: None, 2: 0.25, 3: 0.75, 4: 0.1}),
                "empty": summarize_feature_scores({}),
                "none_eligible": summarize_feature_scores({0: None}),
            },
            "crop_rule": crop_rule_metadata(token_grid=(32, 32), crop_scale=4.0),
        },
    )


def _report(golden: GoldenStore, case: GoldenCase) -> None:
    inputs = case.inputs()
    raw = inputs["raw_activations"]
    image_count = int(case.params["images"])
    image_rows = [
        {"sample_index": index, "generated_image_id": f"golden:{index}", "image_path": f"images/{index:03d}.png"}
        for index in range(image_count)
    ]
    runtimes: list[UnitRuntime] = []
    for ordinal, unit in enumerate(case.params["units"]):
        family, norm_id = str(unit).split("__", 1)
        spec = SAEUnitSpec.from_mapping(unit_config(family, norm_id))
        bundle = CheckpointBundle(
            sae=toy_sae(inputs, f"{spec.id}/", family),
            normalizer=toy_normalizer(inputs, f"{spec.id}/", norm_id),
            metadata={"sae_type": family, "selection": {"best_step": 4}},
            optimizer_state=None,
            trainer_state={
                "dead_tracker": {
                    "last_active_at": torch.arange(N_LATENTS) * 3,
                    "tokens_seen": 400,
                    "examples_until_dead": 256,
                }
            },
        )
        sampled = deterministic_feature_sample(
            spec.id, feature_count=N_LATENTS, sample_count=int(case.params["sampled_features"]), seed=0
        )
        runtimes.append(
            UnitRuntime(
                ordinal=ordinal,
                spec=spec,
                bundle=bundle,
                checkpoint_path=Path("best.pt"),
                checkpoint_sha256="golden",
                hook_name="layer_14",
                sampled_features=sampled,
                positive_counts=torch.zeros(N_LATENTS, dtype=torch.long),
                raw_moments=None if norm_id == "layernorm_sqrt_d" else ReconstructionMoments(),
                evidence=TopEvidenceTracker(feature_indices=sampled, top_units=int(case.params["top_units"])),
            )
        )
    chunk = int(case.params["chunk_images"])
    for start in range(0, image_count, chunk):
        for runtime in runtimes:
            evaluate_unit_batch(
                runtime,
                raw[start : start + chunk],
                image_count=chunk,
                sample_start=start,
                image_rows=image_rows[start : start + chunk],
                compute_dtype="fp32",
                sae_batch_size_tokens=int(case.params["sae_batch_size_tokens"]),
            )
    unit_rows = [unit_metrics(runtime) for runtime in runtimes]
    evidence_rows: list[dict[str, Any]] = []
    global_indices: list[int] = []
    for runtime in runtimes:
        assert runtime.evidence is not None
        offset = runtime.ordinal * N_LATENTS
        evidence_rows.extend(runtime.evidence.rows(unit_id=runtime.spec.id, global_offset=offset))
        global_indices.extend(offset + index for index in runtime.sampled_features)
    score_rows, summary = evaluate_semantic_coherence(
        evidence_rows,
        artifact_root=case.path("inputs"),
        token_grid=(4, 4),
        crop_scale=4.0,
        encoders={"pixel_block": PixelBlockEncoder()},
        top_units=int(case.params["top_units"]),
        feature_indices=global_indices,
    )
    rewritten, unit_semantic = semantic_unit_summaries(score_rows, runtimes, encoder_names=["pixel_block"])
    for row in unit_rows:
        row["semantic_coherence"] = unit_semantic[row["unit_id"]]
    golden.check(
        case,
        {
            "unit_rows": strip_volatile(unit_rows),
            "evidence_rows": evidence_rows,
            "score_rows": rewritten,
            "summary": summary,
            "positive_counts": {runtime.spec.id: runtime.positive_counts for runtime in runtimes},
        },
    )


RUNNERS: dict[str, Runner] = {
    "evaluate/reconstruction/moments_and_ev": _reconstruction,
    "evaluate/sampling/deterministic_feature_sample": _sampling,
    "evaluate/utilization/image_maxima_and_dead_features": _utilization,
    "evaluate/semantic/coherence_fake_encoder": _semantic,
    "evaluate/report/post_training_units": _report,
}


def test_every_case_has_a_runner(golden: GoldenStore) -> None:
    assert set(golden.ids("evaluate/")) == set(RUNNERS)


@pytest.mark.parametrize("case_id", CASE_IDS)
def test_evaluate_case(golden: GoldenStore, case_id: str) -> None:
    RUNNERS[case_id](golden, golden.case(case_id))
