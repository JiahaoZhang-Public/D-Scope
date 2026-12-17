"""Average-rank AUROC and scene-clustered bootstrap intervals of the concept readout."""

from __future__ import annotations

import math

import numpy as np
import pytest

from dscope.applications.readout.metrics import (
    auroc,
    auroc_columns,
    average_ranks,
    paired_bootstrap_auroc_delta,
    scene_bootstrap_auroc,
)


def _brute_force_ranks(values: np.ndarray) -> np.ndarray:
    return np.array([np.sum(values < value) + (np.sum(values == value) + 1) / 2 for value in values])


def test_average_ranks_match_brute_force_with_ties_along_each_column() -> None:
    rng = np.random.default_rng(0)
    values = rng.integers(0, 4, size=(25, 6)).astype(float)

    ranks = average_ranks(values, axis=0)

    for column in range(values.shape[1]):
        assert ranks[:, column] == pytest.approx(_brute_force_ranks(values[:, column]))
    assert average_ranks(values.T, axis=1) == pytest.approx(ranks.T)


def test_auroc_is_rank_based_and_handles_ties() -> None:
    labels = np.array([0, 0, 1, 1])

    assert auroc(labels, [0.1, 0.2, 0.3, 0.4]) == 1.0
    assert auroc(labels, [0.4, 0.3, 0.2, 0.1]) == 0.0
    assert auroc(labels, [1.0, 1.0, 1.0, 1.0]) == 0.5
    assert auroc(labels, [0.0, 2.0, 1.0, 3.0]) == 0.75
    assert auroc_columns(labels, np.array([[0.1, 1.0], [0.2, 1.0], [0.3, 1.0], [0.4, 1.0]])).tolist() == [1.0, 0.5]
    with pytest.raises(ValueError, match="both label classes"):
        auroc([1, 1], [0.1, 0.2])


def _clustered_data() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(1)
    scenes = np.repeat([f"scene_{index:02d}" for index in range(12)], 4)
    labels = np.tile([1.0, 1.0, 0.0, 0.0], 12)
    scores = labels + rng.normal(0.0, 0.8, size=labels.size)
    return labels, scores, scenes


def test_scene_bootstrap_excludes_uncertain_rows_and_is_seeded() -> None:
    labels, scores, scenes = _clustered_data()
    labels[3] = math.nan

    first = scene_bootstrap_auroc(labels, {"a": scores, "b": -scores}, scenes, resamples=200, seed=7)
    second = scene_bootstrap_auroc(labels, {"a": scores, "b": -scores}, scenes, resamples=200, seed=7)

    assert first == second
    assert (first["n_resolved"], first["n_uncertain"], first["n_scene_clusters"]) == (47, 1, 12)
    assert first["bootstrap_valid"] + first["bootstrap_invalid_one_class"] == 200
    a, b = first["methods"]["a"], first["methods"]["b"]
    assert a["auroc"] == pytest.approx(1.0 - b["auroc"])
    assert a["ci95"][0] <= a["auroc"] <= a["ci95"][1]


def test_scene_bootstrap_reports_one_class_populations_without_aurocs() -> None:
    result = scene_bootstrap_auroc(np.zeros(4), {"a": np.arange(4.0)}, np.array(["s0", "s0", "s1", "s1"]))

    assert result["methods"] == {"a": {"auroc": None, "ci95": None}}
    assert "reason" in result


def test_paired_bootstrap_delta_is_zero_for_the_reference_column() -> None:
    labels, scores, scenes = _clustered_data()
    columns = np.stack([scores, 2 * scores, scores + labels], axis=1)

    result = paired_bootstrap_auroc_delta(labels, columns, scenes, reference_column=0, resamples=100, seed=3)

    assert result["delta"][0] == 0.0
    assert result["delta"][1] == pytest.approx(0.0)
    assert result["ci95"][0] == [0.0, 0.0]
    assert result["delta"][2] > 0.0
    assert result["valid_bootstraps"] == 100
