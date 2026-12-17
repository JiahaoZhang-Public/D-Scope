from __future__ import annotations

import torch

from dscope.sae.auxk import DeadFeatureTracker, compute_auxk_loss


def test_auxk_loss_is_zero_without_dead_features() -> None:
    preacts = torch.randn(4, 6)
    residual = torch.randn(4, 3)
    decoder_weight = torch.randn(3, 6)
    loss = compute_auxk_loss(
        preacts=preacts,
        residual=residual,
        decoder_weight=decoder_weight,
        dead_feature_mask=torch.zeros(6, dtype=torch.bool),
        auxk_k=2,
    )
    assert loss.item() == 0.0


def test_dead_feature_tracker_marks_inactive_features() -> None:
    tracker = DeadFeatureTracker(4, examples_until_dead=3)

    tracker.update(torch.tensor([[0, 1]]), batch_tokens=2)
    assert tracker.summary().dead_count == 0

    tracker.update(torch.tensor([[0, 1]]), batch_tokens=2)
    dead_mask = tracker.dead_mask

    assert dead_mask.tolist() == [False, False, True, True]
    assert tracker.summary().dead_ratio == 0.5


def test_dead_feature_tracker_can_skip_frequency_transfer() -> None:
    tracker = DeadFeatureTracker(5, examples_until_dead=3)
    tracker.update(torch.tensor([[0, 1], [1, 3]]), batch_tokens=2)

    compact = tracker.summary(include_activation_frequency=False)
    complete = tracker.summary()

    assert compact.activation_frequency == []
    assert complete.activation_frequency == [0.5, 1.0, 0.0, 0.5, 0.0]
    assert tracker.activation_counts.tolist() == [1, 2, 0, 1, 0]
