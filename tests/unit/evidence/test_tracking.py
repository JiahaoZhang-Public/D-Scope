"""Per-feature top-unit tracking and top unique-image evidence (``dscope.evidence.tracking``)."""

from __future__ import annotations

import pytest
import torch

from dscope.evidence.tracking import FeatureTopTracker, stable_top_evidence


def test_feature_top_tracker_keeps_top_units_and_refs() -> None:
    tracker = FeatureTopTracker(
        n_features=2,
        top_units=2,
        device=torch.device("cpu"),
    )
    activations = torch.tensor(
        [
            [0.5, 3.0],
            [2.0, 0.0],
            [1.0, 4.0],
        ]
    )

    tracker.update(
        activations,
        sample_indices=torch.tensor([10, 11, 12]),
        token_indices=torch.tensor([0, 1, 2]),
    )
    snapshot = tracker.snapshot()

    assert snapshot.feature_indices.tolist() == [0, 1]
    assert snapshot.values[0].tolist() == [2.0, 1.0]
    assert snapshot.sample_indices[0].tolist() == [11, 12]
    assert snapshot.token_indices[1].tolist() == [2, 0]
    assert snapshot.feature_mass.tolist() == [3.5, 7.0]
    assert snapshot.activation_count.tolist() == [3, 2]

    prefix = snapshot.select_features(max_features=2, min_units=1).take_prefix(1)

    assert prefix.values.shape == (1, 2)
    assert prefix.feature_indices.tolist() == [1]


def test_feature_top_tracker_select_features_can_be_empty() -> None:
    tracker = FeatureTopTracker(n_features=3, top_units=2, device=torch.device("cpu"))
    tracker.update(torch.zeros(4, 3), sample_indices=torch.arange(4), token_indices=torch.arange(4))

    selected = tracker.snapshot().select_features(max_features=2, min_units=1)

    assert selected.values.shape == (0, 2)
    assert selected.token_count == 4


def test_feature_top_tracker_validates_shapes() -> None:
    tracker = FeatureTopTracker(n_features=2, top_units=1, device=torch.device("cpu"))
    with pytest.raises(ValueError, match="feature dimension"):
        tracker.update(torch.zeros(2, 3), sample_indices=torch.arange(2), token_indices=torch.arange(2))


def test_stable_top_evidence_requires_unique_images_and_breaks_ties_by_image() -> None:
    maxima = torch.tensor(
        [
            [1.0, 0.0, 4.0],
            [3.0, 0.0, 4.0],
            [2.0, 1.0, 2.0],
            [0.0, 0.0, 1.0],
        ]
    )
    tokens = torch.tensor(
        [
            [10, 11, 12],
            [20, 21, 22],
            [30, 31, 32],
            [40, 41, 42],
        ],
        dtype=torch.int32,
    )

    features, scores, images, selected_tokens = stable_top_evidence(maxima, tokens, top_units=2)

    assert features.tolist() == [0, 2]
    assert scores.tolist() == [[3.0, 2.0], [4.0, 4.0]]
    assert images.tolist() == [[1, 2], [0, 1]]
    assert selected_tokens.tolist() == [[20, 30], [12, 22]]


def test_stable_top_evidence_without_eligible_features() -> None:
    eligible, scores, images, tokens = stable_top_evidence(torch.zeros(3, 2), torch.zeros(3, 2), top_units=2)

    assert eligible.numel() == 0
    assert scores.shape == images.shape == tokens.shape == (0, 2)
