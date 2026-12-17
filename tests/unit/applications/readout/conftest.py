"""Shared synthetic readout design for the ``dscope.applications.readout`` and ``dscope readout`` tests.

4 discovery + 4 paired-test scenes (2 prompts x 2 seeds) and 2 hard-negative
prompts x 2 seeds (36 images). Human labels equal the prompt labels except for
one uncertain discovery image (``img_001``) and one paired-test image whose
positive prompt was labeled negative (``img_017``). Pooled scores are uniform
noise except feature ``SIGNAL_FEATURE``, which separates the human labels at
every K.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from dscope.applications.readout.data import ReadoutImage

DESIGN: dict[str, Any] = {
    "images": 36,
    "partitions": {
        "discovery": {"split": "discovery", "subset": "paired", "images": 16},
        "test_paired": {"split": "test", "subset": "paired", "images": 16},
        "test_hard_negative": {"split": "test", "subset": "hard_negative", "images": 4},
    },
    "disjoint_fields": ["scene_id", "template_family"],
}
SIGNAL_FEATURE = 2

PooledFactory = Callable[[list[ReadoutImage], dict[str, float], list[int]], np.ndarray]


def _images() -> list[ReadoutImage]:
    specs: list[tuple[str, str, str, str, int]] = []
    for split, prefix in (("discovery", "disc"), ("test", "test")):
        for scene in range(4):
            for y_prompt in (1, 0):
                specs.append((split, "paired", f"{prefix}_scene_{scene}", f"{prefix}_family_{scene % 2}", y_prompt))
    for scene in range(2):
        specs.append(("test", "hard_negative", f"hard_scene_{scene}", "hard_family", 0))
    images = []
    for split, subset, scene, family, y_prompt in specs:
        for seed in (0, 42):
            row = len(images)
            images.append(
                ReadoutImage(
                    row_index=row,
                    image_id=f"img_{row:03d}",
                    split=split,
                    subset=subset,
                    scene_id=scene,
                    template_family=family,
                    prompt=f"{scene} prompt {y_prompt}",
                    seed=seed,
                    y_prompt=y_prompt,
                    image_path=f"images/img_{row:03d}.png",
                    activation_path=f"activations/img_{row:03d}.safetensors",
                )
            )
    return images


def _labels(images: list[ReadoutImage]) -> dict[str, float]:
    labels = {image.image_id: float(image.y_prompt) for image in images}
    labels["img_001"] = math.nan
    labels["img_017"] = 0.0
    return labels


def _pooled(images: list[ReadoutImage], labels: dict[str, float], ks: list[int]) -> np.ndarray:
    rng = np.random.default_rng(5)
    pooled = rng.uniform(0.0, 1.0, size=(len(images), len(ks), 6))
    for position, image in enumerate(images):
        label = labels[image.image_id]
        pooled[position, :, SIGNAL_FEATURE] = (0.0 if math.isnan(label) else label) * 3.0 + rng.uniform(0.0, 0.5)
    return pooled


@pytest.fixture
def readout_design() -> dict[str, Any]:
    """Partition sizes and disjoint fields of the synthetic design (a ``design`` config block)."""
    return copy.deepcopy(DESIGN)


@pytest.fixture
def signal_feature() -> int:
    """The feature whose pooled scores separate the human labels."""
    return SIGNAL_FEATURE


@pytest.fixture
def synthetic_images() -> list[ReadoutImage]:
    """The 36 images of the synthetic design, in row order."""
    return _images()


@pytest.fixture
def synthetic_labels(synthetic_images: list[ReadoutImage]) -> dict[str, float]:
    """Human labels of ``synthetic_images``: 1.0 / 0.0, NaN for the uncertain image."""
    return _labels(synthetic_images)


@pytest.fixture
def synthetic_pooled() -> PooledFactory:
    """``(images, labels, ks) -> [images, len(ks), 6]`` pooled scores with the planted signal feature."""
    return _pooled
