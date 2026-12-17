"""Index, labels, feature selection, pooling and held-out evaluation of the concept readout."""

from __future__ import annotations

import csv
import math
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from dscope.applications.readout.data import LabelPolicy, ReadoutImage, load_index, load_labels, validate_design
from dscope.applications.readout.evaluation import BootstrapConfig, evaluate_readout, k_sensitivity
from dscope.applications.readout.pooling import encode_tokens, topk_means
from dscope.applications.readout.selection import (
    rank_text_contrast,
    select_discovery_feature,
    text_contrast_scores,
)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_index_round_trip_and_design_checks(
    tmp_path: Path, synthetic_images: list[ReadoutImage], readout_design: dict[str, Any]
) -> None:
    images = synthetic_images
    _write_csv(tmp_path / "index.csv", [image.__dict__ for image in images])

    loaded = load_index(tmp_path / "index.csv")

    assert loaded == images
    validate_design(loaded, readout_design)
    with pytest.raises(ValueError, match="expected 40 images"):
        validate_design(loaded, {**readout_design, "images": 40})
    leaked = [*loaded[:-1], ReadoutImage(**{**loaded[-1].__dict__, "scene_id": "disc_scene_0"})]
    with pytest.raises(ValueError, match="share scene_id"):
        validate_design(leaked, readout_design)


def test_labels_exclude_uncertain_and_age_uncertain_and_reject_blanks(
    tmp_path: Path, synthetic_images: list[ReadoutImage]
) -> None:
    images = synthetic_images[:4]
    rows = [
        {"image_id": "img_000", "y_image": "1", "reason": "", "reviewer": "human"},
        {"image_id": "img_001", "y_image": "uncertain", "reason": "", "reviewer": "human"},
        {"image_id": "img_002", "y_image": "0", "reason": "[age_uncertain] unclear", "reviewer": "human"},
        {"image_id": "img_003", "y_image": "", "reason": "", "reviewer": "human"},
    ]
    _write_csv(tmp_path / "labels.csv", rows)
    policy = LabelPolicy()

    labels = load_labels(tmp_path / "labels.csv", images, policy, required=["img_000", "img_001", "img_002"])

    assert labels["img_000"] == 1.0
    assert math.isnan(labels["img_001"]) and math.isnan(labels["img_002"])
    assert "img_003" not in labels
    with pytest.raises(ValueError, match="blank or invalid"):
        load_labels(tmp_path / "labels.csv", images, policy)
    with pytest.raises(ValueError, match="reviewer"):
        load_labels(tmp_path / "labels.csv", images, LabelPolicy(reviewer="expert"), required=["img_000"])


def test_text_contrast_ranks_by_score_then_lowest_feature_id() -> None:
    embeddings = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])

    scores = text_contrast_scores(embeddings, np.array([2.0, 0.0]), np.array([0.0, 1.0]))
    ranked = rank_text_contrast(scores, np.array([9, 3, 4, 7]), top=3)

    assert scores == pytest.approx([1.0, -1.0, 1.0, 0.0])
    assert [row["feature_id"] for row in ranked] == [4, 9, 7]


def test_discovery_selection_finds_the_planted_feature_and_breaks_ties_low() -> None:
    labels = np.array([1.0, 1.0, 0.0, 0.0, math.nan])
    scores = np.array([[0.2, 0.9, 0.9], [0.1, 0.8, 0.8], [0.3, 0.1, 0.1], [0.4, 0.2, 0.2], [9.0, 0.0, 0.0]])

    choice = select_discovery_feature(scores, labels)

    assert choice["selected_feature_id"] == 1
    assert choice["discovery_auroc"] == 1.0
    assert choice["discovery_tie_count"] == 2
    assert (choice["n_discovery_resolved"], choice["n_discovery_uncertain"]) == (4, 1)


def test_topk_means_average_the_largest_token_activations() -> None:
    activations = torch.tensor([[1.0, 0.0], [3.0, 5.0], [2.0, 1.0], [0.0, 0.0]])

    pooled = topk_means(activations, [1, 2, 4])

    assert pooled.tolist() == [[3.0, 5.0], [2.5, 3.0], [1.5, 1.5]]
    with pytest.raises(ValueError, match="every K"):
        topk_means(activations, [5])


def test_encode_tokens_uses_raw_space_only_for_raw_space_normalizations() -> None:
    class Sae:
        def __call__(self, x: torch.Tensor) -> SimpleNamespace:
            return SimpleNamespace(acts=torch.relu(x))

    class Normalizer:
        def __init__(self, kind: str) -> None:
            self.config = SimpleNamespace(type=kind)

        def transform(self, x: torch.Tensor) -> torch.Tensor:
            return x - 10.0

    hidden = torch.tensor([[1.0, -2.0]], dtype=torch.bfloat16)

    raw = encode_tokens(SimpleNamespace(sae=Sae(), normalizer=Normalizer("mean_center")), hidden)  # type: ignore[arg-type]
    scaled = encode_tokens(SimpleNamespace(sae=Sae(), normalizer=Normalizer("rms")), hidden)  # type: ignore[arg-type]

    assert raw.tolist() == [[1.0, 0.0]]
    assert scaled.tolist() == [[0.0, 0.0]]


def test_evaluate_readout_reports_prompt_and_image_populations(
    synthetic_images: list[ReadoutImage],
    synthetic_labels: dict[str, float],
    synthetic_pooled: Callable[..., np.ndarray],
    signal_feature: int,
) -> None:
    images, labels = synthetic_images, synthetic_labels
    pooled = synthetic_pooled(images, labels, [1])
    scores = {"B": pooled[:, 0, signal_feature], "noise": pooled[:, 0, 0]}

    result = evaluate_readout(images, labels, scores, BootstrapConfig(resamples=50, seed=1))

    prompt, image = result["paired_test_y_prompt"], result["all_test_y_image"]
    assert (prompt["n_resolved"], prompt["n_positive"], prompt["n_scene_clusters"]) == (16, 8, 4)
    assert (image["n_resolved"], image["n_positive"], image["n_negative"], image["n_scene_clusters"]) == (20, 7, 13, 6)
    assert image["methods"]["B"]["auroc"] == 1.0
    assert prompt["methods"]["B"]["auroc"] < 1.0
    assert evaluate_readout(images, None, scores, BootstrapConfig(resamples=5))["all_test_y_image"] is None


def test_k_sensitivity_reselects_per_k_before_reading_test_scores(
    synthetic_images: list[ReadoutImage],
    synthetic_labels: dict[str, float],
    synthetic_pooled: Callable[..., np.ndarray],
    signal_feature: int,
) -> None:
    images, labels = synthetic_images, synthetic_labels
    ks = [1, 2, 4]
    pooled = synthetic_pooled(images, labels, ks)

    tables = k_sensitivity(
        images,
        labels,
        pooled,
        ks,
        fixed_feature=signal_feature,
        reference_k=2,
        token_count=4,
        bootstrap=BootstrapConfig(resamples=40, seed=2),
    )

    assert [row["selected_feature_id"] for row in tables["discovery_choices"]] == [signal_feature] * 3
    assert [row["patch_fraction"] for row in tables["summary"]] == [0.25, 0.5, 1.0]
    assert all(row["fixed_test_image_auroc"] == 1.0 for row in tables["summary"])
    assert [row["image_auroc_delta"] for row in tables["fixed_delta_vs_reference"]] == [0.0, 0.0, 0.0]
    assert {row["scene_id"] for row in tables["same_prompt_pairs"]} == {"test_scene_0"}
