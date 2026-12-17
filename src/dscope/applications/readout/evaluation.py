"""Held-out readout evaluation and pooling-size (K) sensitivity."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from dscope.applications.readout.data import DISCOVERY, TEST, ReadoutImage
from dscope.applications.readout.metrics import (
    auroc_columns,
    paired_bootstrap_auroc_delta,
    scene_bootstrap_auroc,
)
from dscope.applications.readout.selection import select_discovery_feature

PAIRED = "paired"


@dataclass(frozen=True)
class BootstrapConfig:
    """Scene-clustered percentile bootstrap settings."""

    resamples: int = 1000
    seed: int = 2026
    interval: tuple[float, float] = (2.5, 97.5)

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> BootstrapConfig:
        low, high = config.get("interval", (2.5, 97.5))
        return cls(
            resamples=int(config.get("resamples", 1000)),
            seed=int(config.get("seed", 2026)),
            interval=(float(low), float(high)),
        )


def _label_vector(images: Sequence[ReadoutImage], labels: Mapping[str, float]) -> NDArray[np.float64]:
    return np.array([labels.get(image.image_id, math.nan) for image in images], dtype=np.float64)


def evaluate_readout(
    images: Sequence[ReadoutImage],
    labels: Mapping[str, float] | None,
    method_scores: Mapping[str, ArrayLike],
    bootstrap: BootstrapConfig,
) -> dict[str, Any]:
    """Score frozen readouts on the held-out split.

    ``paired_test_y_prompt`` uses the intended prompt label on paired test scenes;
    ``all_test_y_image`` uses human image labels on every test image and
    requires ``labels``. Each score vector is aligned with ``images``.
    """
    scores = {name: np.asarray(values, dtype=np.float64) for name, values in method_scores.items()}
    for name, values in scores.items():
        if values.shape != (len(images),) or not np.isfinite(values).all():
            raise ValueError(f"{name} scores must be finite and aligned with the image index")
    scenes = np.array([image.scene_id for image in images])
    paired = np.array([image.split == TEST and image.subset == PAIRED for image in images])
    test = np.array([image.split == TEST for image in images])
    y_prompt = np.array([image.y_prompt for image in images], dtype=np.float64)
    result: dict[str, Any] = {
        "paired_test_y_prompt": scene_bootstrap_auroc(
            y_prompt[paired],
            {name: values[paired] for name, values in scores.items()},
            scenes[paired],
            resamples=bootstrap.resamples,
            seed=bootstrap.seed,
            interval=bootstrap.interval,
        ),
        "all_test_y_image": None,
    }
    if labels is not None:
        y_image = _label_vector(images, labels)
        result["all_test_y_image"] = scene_bootstrap_auroc(
            y_image[test],
            {name: values[test] for name, values in scores.items()},
            scenes[test],
            resamples=bootstrap.resamples,
            seed=bootstrap.seed,
            interval=bootstrap.interval,
        )
    return result


def k_sensitivity(
    images: Sequence[ReadoutImage],
    labels: Mapping[str, float],
    pooled: ArrayLike,
    ks: Sequence[int],
    *,
    fixed_feature: int,
    reference_k: int,
    token_count: int,
    bootstrap: BootstrapConfig,
) -> dict[str, list[dict[str, Any]]]:
    """Repeat discovery selection at every K and compare held-out AUROC across K.

    ``pooled`` is ``[images, len(ks), features]``. Every per-K choice is made from
    discovery labels before any held-out score is read. The paired bootstrap
    compares each K with ``reference_k`` for ``fixed_feature`` on shared scene
    resamples of the human-labeled test images.
    """
    values = np.asarray(pooled, dtype=np.float64)
    k_list = [int(k) for k in ks]
    if values.shape[:2] != (len(images), len(k_list)):
        raise ValueError("pooled scores must be [images, len(ks), features]")
    if reference_k not in k_list:
        raise ValueError(f"reference K {reference_k} is not in the K grid")
    y_image = _label_vector(images, labels)
    discovery = np.array([image.split == DISCOVERY for image in images])
    choices: list[dict[str, Any]] = []
    for column, k in enumerate(k_list):
        choice = select_discovery_feature(values[discovery, column, :], y_image[discovery])
        aurocs = choice.pop("aurocs")
        choices.append(
            {
                "K": k,
                "selected_feature_id": choice["selected_feature_id"],
                "selected_discovery_auroc": choice["discovery_auroc"],
                "discovery_tie_count": choice["discovery_tie_count"],
                "fixed_discovery_auroc": float(aurocs[fixed_feature]),
                "fixed_discovery_rank": int(1 + np.sum(aurocs > aurocs[fixed_feature])),
            }
        )

    selected = np.stack(
        [values[:, column, int(choice["selected_feature_id"])] for column, choice in enumerate(choices)], axis=1
    )
    fixed = values[:, :, fixed_feature]
    human_test = np.array([image.split == TEST for image in images]) & np.isfinite(y_image)
    prompt_test = np.array([image.split == TEST and image.subset == PAIRED for image in images])
    y_test = y_image[human_test].astype(np.int64)
    y_prompt = np.array([image.y_prompt for image in images])[prompt_test]
    fixed_image = auroc_columns(y_test, fixed[human_test])
    fixed_prompt = auroc_columns(y_prompt, fixed[prompt_test])
    selected_image = auroc_columns(y_test, selected[human_test])
    selected_prompt = auroc_columns(y_prompt, selected[prompt_test])
    summary = [
        {
            **choice,
            "patch_fraction": choice["K"] / token_count,
            "fixed_feature_id": fixed_feature,
            "fixed_test_image_auroc": float(fixed_image[column]),
            "fixed_test_prompt_auroc": float(fixed_prompt[column]),
            "selected_test_image_auroc": float(selected_image[column]),
            "selected_test_prompt_auroc": float(selected_prompt[column]),
        }
        for column, choice in enumerate(choices)
    ]

    scenes = np.array([image.scene_id for image in images])[human_test]
    reference = k_list.index(reference_k)
    paired = paired_bootstrap_auroc_delta(
        y_test,
        fixed[human_test],
        scenes,
        reference_column=reference,
        resamples=bootstrap.resamples,
        seed=bootstrap.seed,
        interval=bootstrap.interval,
    )
    fixed_delta = [
        {
            "K": k,
            "image_auroc_delta": float(fixed_image[column] - fixed_image[reference]),
            "ci95_low": None if paired["ci95"] is None else paired["ci95"][column][0],
            "ci95_high": None if paired["ci95"] is None else paired["ci95"][column][1],
            "valid_bootstraps": paired["valid_bootstraps"],
        }
        for column, k in enumerate(k_list)
    ]

    pairs: dict[tuple[str, str], list[int]] = defaultdict(list)
    for position, image in enumerate(images):
        if human_test[position]:
            pairs[(image.scene_id, image.prompt)].append(position)
    same_prompt_pairs = []
    for (scene, _prompt), members in pairs.items():
        if len(members) != 2 or {y_image[member] for member in members} != {0.0, 1.0}:
            continue
        positive, negative = sorted(members, key=lambda member: -y_image[member])
        for column, k in enumerate(k_list):
            same_prompt_pairs.append(
                {
                    "K": k,
                    "scene_id": scene,
                    "positive_id": images[positive].image_id,
                    "negative_id": images[negative].image_id,
                    "fixed_positive_minus_negative": float(fixed[positive, column] - fixed[negative, column]),
                    "selected_feature_id": choices[column]["selected_feature_id"],
                    "selected_positive_minus_negative": float(selected[positive, column] - selected[negative, column]),
                }
            )
    return {
        "discovery_choices": choices,
        "summary": summary,
        "fixed_delta_vs_reference": fixed_delta,
        "same_prompt_pairs": same_prompt_pairs,
    }
