from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch
from scripts.steering_eval.common import image_key
from scripts.steering_eval.index_worker import pooled_index
from scripts.steering_eval.prepare_campaign import select_conditions


def test_cache_key_reuses_retrieval_labels_but_separates_generation_inputs() -> None:
    row = {
        "unit": "sae",
        "case_id": "case",
        "seed": 0,
        "feature_id": 5,
        "rho": 0.3,
        "mask_id": "sam3",
        "method": "direct",
    }
    assert image_key(row) == image_key({**row, "method": "contrastive"})
    for field, value in [("unit", "other"), ("seed", 1), ("feature_id", 6), ("rho", 0.5), ("mask_id", "unmasked")]:
        assert image_key(row) != image_key({**row, field: value})


def test_heldout_strength_is_selected_only_on_other_concepts_and_shared_across_seeds() -> None:
    rows = []
    for target, fold in [("a", 0), ("b", 1)]:
        for seed in [0, 1, 2]:
            for rho in [0.1, 0.3]:
                score = 10.0 if rho == (0.1 if fold == 0 else 0.3) else 0.0
                rows.append(
                    {
                        "method": "m",
                        "case_id": target,
                        "target_id": target,
                        "seed": seed,
                        "rho": rho,
                        "region_delta": score,
                        "lpips_out": 0.1,
                        "mask_valid": True,
                        "active_mask": True,
                        "error": None,
                    }
                )
    _, heldout, strengths = select_conditions(pd.DataFrame(rows), {"a": 0, "b": 1})
    assert set(heldout[heldout["target_id"] == "a"]["rho"]) == {0.3}
    assert set(heldout[heldout["target_id"] == "b"]["rho"]) == {0.1}
    assert len(strengths) == 2 and len(heldout) == 6


def test_evidence_pooling_separates_candidate_availability_from_common_pool() -> None:
    evidence = {
        "feature_ids": torch.tensor([10, 20]),
        "image_ids": torch.tensor([[0, 1], [0, 1]]),
        "token_ids": torch.zeros((2, 2), dtype=torch.long),
        "activations": torch.tensor([[3.0, 1.0], [2.0, 0.0]]),
    }
    patches = {"keys": torch.tensor([0, 1024]), "embeddings": torch.eye(2)}
    weighted = pooled_index(evidence, patches, 2)
    uniform = pooled_index(evidence, patches, 2, uniform=True)
    assert weighted["feature_ids"].tolist() == [10]
    torch.testing.assert_close(
        weighted["embeddings"].float(), torch.tensor([[3.0, 1.0]]) / np.sqrt(10), atol=1e-3, rtol=1e-3
    )
    torch.testing.assert_close(uniform["embeddings"].float(), torch.ones((1, 2)) / np.sqrt(2), atol=1e-3, rtol=1e-3)
    assert pooled_index(evidence, patches, 1)["feature_ids"].tolist() == [10, 20]
    assert pooled_index(evidence, patches, 1, common=torch.tensor([True, False]))["feature_ids"].tolist() == [10]


def test_direct_contrastive_agreement_pairs_each_case(tmp_path) -> None:
    from scripts.steering_eval.retrieval_stage import write_diagnostics

    (tmp_path / "results").mkdir()
    rows = [
        {"variant": "visual", "case_id": case, "strategy": strategy, "feature_id": feature}
        for case, strategy, feature in [
            ("a", "direct", 1),
            ("a", "contrastive", 1),
            ("b", "direct", 2),
            ("b", "contrastive", 3),
        ]
    ]
    write_diagnostics(tmp_path, "visual", pd.DataFrame(rows))
    result = pd.read_csv(tmp_path / "results/direct_contrastive_agreement_visual.csv").iloc[0]
    assert result["count"] == 2
    assert result["mean"] == pytest.approx(0.5)


def test_vlm_preserves_coverage_but_uses_valid_masks_for_scores() -> None:
    from scripts.steering_eval.summarize_campaign import vlm_summary

    frame = pd.DataFrame(
        {
            "selection": ["fixed"] * 3,
            "method": ["direct"] * 3,
            "judge": ["model"] * 3,
            "target_id": ["concept"] * 3,
            "image_key": ["a", "b", "invalid"],
            "active_mask": [True, True, False],
            "target_success_rate": [1.0, 0.0, 1.0],
            "object_preservation": [2, 0, 2],
            "outside_preservation": [2, 0, 2],
        }
    )
    result = vlm_summary(frame, final=True).iloc[0]
    assert result["judged_images"] == 3
    assert result["valid_mask_images"] == 2
    assert result["target_success_rate"] == pytest.approx(0.5)
    assert result["object_preservation"] == pytest.approx(1.0)
    assert result["target_success_rate_ci_low"] == pytest.approx(0.5)


def test_r3_exclusions_preserve_visual_vectors_and_valid_random_draws() -> None:
    from scripts.steering_eval.retrieval_stage import exclude_features, sample_features

    index = {"feature_ids": torch.tensor([1, 2, 3]), "visual_embeddings": torch.eye(3)}
    filtered = exclude_features(index, {2})
    assert filtered["feature_ids"].tolist() == [1, 3]
    torch.testing.assert_close(filtered["visual_embeddings"], torch.eye(3)[[0, 2]])
    assert index["feature_ids"].tolist() == [1, 2, 3]
    original = sample_features(index["feature_ids"], set(), 100)
    revised = sample_features(index["feature_ids"], {2}, 100)
    assert bool((original == 2).any())
    assert not bool((revised == 2).any())
    torch.testing.assert_close(revised[original != 2], original[original != 2])
    torch.testing.assert_close(revised, sample_features(index["feature_ids"], {2}, 100))
