from __future__ import annotations

import torch

from dscope.evaluate.monosemanticity import (
    MonosemanticityConfig,
    compute_activation_ms,
)


def test_activation_ms_is_high_for_consistent_top_units() -> None:
    embeddings = torch.tensor(
        [
            [1.0, 0.0],
            [0.9, 0.1],
            [0.8, 0.2],
            [-1.0, 0.0],
            [-0.9, -0.1],
            [-0.8, -0.2],
        ]
    )
    activations = torch.tensor(
        [
            [3.0, 0.0],
            [2.0, 0.0],
            [1.0, 0.0],
            [0.0, 3.0],
            [0.0, 2.0],
            [0.0, 1.0],
        ]
    )

    metrics = compute_activation_ms(
        embeddings,
        activations,
        MonosemanticityConfig(max_tokens=6, max_features=2, top_units=3),
    )

    assert metrics.feature_count == 2
    assert metrics.token_count == 6
    assert metrics.ms > 0.99
