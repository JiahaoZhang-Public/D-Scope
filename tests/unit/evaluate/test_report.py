"""Dictionary-quality report quantities (``dscope.evaluate.report``)."""

from __future__ import annotations

import pytest
import torch

from dscope.evaluate.report import (
    ReconstructionMoments,
    TopEvidenceTracker,
    checkpoint_dead_feature_metrics,
    deterministic_feature_sample,
    sampled_dense_image_maxima,
    sampled_image_maxima,
)


def test_reconstruction_moments_aggregate_batches() -> None:
    moments = ReconstructionMoments()
    moments.update(torch.tensor([[1.0, 2.0]]), torch.tensor([[1.0, 1.0]]))
    moments.update(torch.tensor([[3.0, 4.0]]), torch.tensor([[2.0, 4.0]]))

    metrics = moments.metrics()

    assert metrics["mse"] == pytest.approx(0.5)
    assert metrics["explained_variance"] == pytest.approx(0.8)


def test_reconstruction_moments_require_values() -> None:
    with pytest.raises(RuntimeError, match="no values"):
        ReconstructionMoments().metrics()


def test_feature_sample_is_stable_and_unit_specific() -> None:
    first = deterministic_feature_sample("layer_14_output_none", feature_count=128, sample_count=8, seed=0)
    repeated = deterministic_feature_sample("layer_14_output_none", feature_count=128, sample_count=8, seed=0)
    other = deterministic_feature_sample("layer_14_update_none", feature_count=128, sample_count=8, seed=0)

    assert first == repeated
    assert first != other
    assert len(first) == len(set(first)) == 8


def test_sampled_image_maxima_selects_positive_max_and_lowest_token_tie() -> None:
    indices = torch.tensor(
        [
            [1, 2],
            [1, 3],
            [3, 4],
            [1, 3],
            [1, 4],
            [3, 1],
        ]
    )
    values = torch.tensor(
        [
            [0.5, 1.0],
            [2.0, 3.0],
            [3.0, 0.0],
            [4.0, 1.0],
            [4.0, 2.0],
            [5.0, 0.0],
        ]
    )

    rows = sampled_image_maxima(indices, values, torch.tensor([1, 3]), image_count=2)

    assert rows == [
        (1, 0, 1, 2.0),
        (1, 1, 0, 4.0),
        (3, 0, 1, 3.0),
        (3, 1, 2, 5.0),
    ]


def test_sampled_dense_image_maxima_supports_variable_sparsity() -> None:
    acts = torch.tensor(
        [
            [0.0, 1.0, 0.0, 2.0],
            [0.0, 3.0, 0.0, 1.0],
            [0.0, 4.0, 0.0, 0.0],
            [0.0, 2.0, 0.0, 0.0],
        ]
    )

    rows = sampled_dense_image_maxima(acts, torch.tensor([1, 3]), image_count=2)

    assert rows == [(1, 0, 1, 3.0), (3, 0, 0, 2.0), (1, 1, 0, 4.0)]


def test_top_evidence_tracker_keeps_best_unique_images() -> None:
    tracker = TopEvidenceTracker(feature_indices=(3,), top_units=2)
    for sample_index, activation in enumerate((1.0, 3.0, 2.0)):
        tracker.consider(
            feature_index=3,
            activation=activation,
            sample_index=sample_index,
            token_index=sample_index + 5,
            record={"sample_index": sample_index, "generated_image_id": f"image-{sample_index}"},
        )

    rows = tracker.rows(unit_id="unit", global_offset=100)

    assert tracker.eligible_feature_count() == 1
    assert [row["activation"] for row in rows] == [3.0, 2.0]
    assert [row["feature_index"] for row in rows] == [103, 103]


def test_checkpoint_dead_metrics_use_inactivity_window() -> None:
    state = {
        "dead_tracker": {
            "tokens_seen": 100,
            "examples_until_dead": 20,
            "last_active_at": torch.tensor([100, 90, 80, 0]),
        }
    }

    metrics = checkpoint_dead_feature_metrics(state)

    assert metrics["training_dead_feature_count"] == 2
    assert metrics["training_dead_feature_ratio"] == pytest.approx(0.5)
