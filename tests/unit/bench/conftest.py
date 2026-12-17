"""Shared helpers for the ``dscope.bench`` unit tests: synthetic benchmark cases and run directories."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from dscope.bench.runs import cond_dir, ref_dir
from dscope.bench.schema import EXPLICIT_CONFLICT, UNDER_SPECIFIED, BenchmarkCase

CaseFactory = Callable[..., BenchmarkCase]


def build_case(
    case_id: str = "color-001-ctx01",
    *,
    difficulty: str = UNDER_SPECIFIED,
    topic: str = "color",
    target_id: str | None = None,
    split: str = "dev",
    region: str = "dress",
    target: str = "red dress",
) -> BenchmarkCase:
    """One valid record; explicit-conflict cases get a source concept and question."""
    explicit = difficulty == EXPLICIT_CONFLICT
    return BenchmarkCase(
        case_id=case_id,
        topic=topic,
        target_id=target_id or case_id.rsplit("-", 1)[0],
        difficulty=difficulty,
        split=split,
        source_prompt=f"a {region} on a street ({case_id})",
        region_concept=region,
        steering_instruction=f"make the {region} red",
        target_concept=target,
        source_conflict_concept="blue dress" if explicit else None,
        target_prompt=f"a red {region} on a street ({case_id})",
        vqa_target_question="Is the dress red?",
        vqa_source_question="Is the dress blue?" if explicit else None,
    )


def write_reference(
    root: Path,
    case: BenchmarkCase,
    seed: int,
    *,
    size: int = 16,
    box: tuple[int, int, int, int] | None = (4, 4, 12, 12),
    target_box: tuple[int, int, int, int] | None = (2, 2, 10, 10),
    color: tuple[int, int, int] = (32, 32, 32),
) -> Path:
    """Write ``source.png``, ``target.png`` and the source/target masks of one case-seed."""
    directory = ref_dir(root, case.case_id, seed)
    directory.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (size, size), color).save(directory / "source.png")
    Image.new("RGB", (size, size), (color[0] + 100, color[1], color[2])).save(directory / "target.png")
    for name, rect in (("mask_source.png", box), ("mask_target.png", target_box)):
        mask = np.zeros((size, size), dtype=np.uint8)
        if rect is not None:
            left, top, right, bottom = rect
            mask[top:bottom, left:right] = 255
        Image.fromarray(mask).save(directory / name)
    return directory


def write_steered(root: Path, condition: str, case: BenchmarkCase, seed: int, *, size: int = 16) -> Path:
    """Write a ``steered.png`` for one condition and case-seed."""
    directory = cond_dir(root, condition, case.case_id, seed)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "steered.png"
    Image.new("RGB", (size, size), (192, 64, 64)).save(path)
    return path


class FakeScorer:
    """Region scorer double: mean pixel value / 255 plus a tiny text term; records batch sizes and calls."""

    def __init__(self) -> None:
        self.batch_sizes: list[int] = []
        self.requests: list[int] = []

    def score(self, image: Image.Image, text: str) -> float:
        return self.score_many([image], [text], batch_size=1)[0]

    def score_many(self, images: list[Image.Image], texts: list[str], *, batch_size: int) -> list[float]:
        self.batch_sizes.append(batch_size)
        self.requests.append(len(images))
        return [
            float(np.asarray(image).mean()) / 255.0 + len(text) * 1e-4
            for image, text in zip(images, texts, strict=True)
        ]


class FakeLpips:
    """Outside-LPIPS double: mean absolute pixel difference outside the mask; records batch sizes."""

    def __init__(self) -> None:
        self.batch_sizes: list[int] = []

    def outside_lpips(self, source: Image.Image, steered: Image.Image, outside: np.ndarray) -> float:
        return self.outside_lpips_many([source], [steered], [outside], batch_size=1)[0]

    def outside_lpips_many(
        self,
        sources: list[Image.Image],
        steered: list[Image.Image],
        masks: list[np.ndarray],
        *,
        batch_size: int,
    ) -> list[float]:
        self.batch_sizes.append(batch_size)
        values = []
        for source, output, mask in zip(sources, steered, masks, strict=True):
            diff = np.abs(np.asarray(source, dtype=np.float64) - np.asarray(output, dtype=np.float64)).mean(axis=-1)
            values.append(float(diff[mask].mean()) / 255.0 if mask.any() else float("nan"))
        return values


@pytest.fixture
def kit() -> SimpleNamespace:
    """The helpers above: ``case``, ``write_reference``, ``write_steered``, ``Scorer``, ``Lpips``."""
    return SimpleNamespace(
        case=build_case,
        write_reference=write_reference,
        write_steered=write_steered,
        Scorer=FakeScorer,
        Lpips=FakeLpips,
    )
