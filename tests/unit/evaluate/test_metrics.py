from __future__ import annotations

import torch

from dscope.evaluate.metrics import compute_reconstruction_metrics


def test_reconstruction_metrics_report_perfect_reconstruction() -> None:
    x = torch.randn(8, 4)

    metrics = compute_reconstruction_metrics(x, x)

    assert metrics.mse == 0.0
    assert metrics.explained_variance == 1.0
