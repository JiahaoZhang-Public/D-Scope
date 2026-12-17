"""Mask utilities, SigLIP region scores, LPIPS-out and the SAM 3 mask rule (``dscope.bench.metrics``)."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from PIL import Image
from torch import Tensor, nn

from dscope.bench.metrics import region_score
from dscope.bench.metrics.masks import (
    area_fraction,
    bbox_with_margin,
    binarize,
    dilate,
    iou,
    load_mask,
    patch_coverage,
)
from dscope.bench.metrics.preservation import LpipsOutside, object_persistence
from dscope.bench.metrics.region_score import (
    batched_region_and_leakage_deltas,
    batched_region_deltas,
    gray_out,
    leakage_delta,
    region_delta,
)
from dscope.bench.metrics.segmentation import Sam3Segmenter, combine_instance_masks, save_mask


def square_mask(size: int = 32, lo: int = 10, hi: int = 20) -> np.ndarray:
    m = np.zeros((size, size), dtype=bool)
    m[lo:hi, lo:hi] = True
    return m


def test_dilate_grows_area_monotonically() -> None:
    m = square_mask()
    a0 = area_fraction(m)
    a1 = area_fraction(dilate(m, 1))
    a3 = area_fraction(dilate(m, 3))
    assert a0 < a1 < a3
    assert dilate(m, 0).sum() == m.sum()


def test_dilate_exact_square_growth() -> None:
    m = square_mask(32, 10, 20)  # 10x10 square
    d = dilate(m, 2)  # 8-neighborhood => 14x14 square
    assert d.sum() == 14 * 14


def test_iou_values() -> None:
    a = square_mask(32, 10, 20)
    assert iou(a, a) == 1.0
    b = np.zeros_like(a)
    assert iou(a, b) == 0.0
    c = square_mask(32, 15, 25)  # 5x5 overlap of two 10x10 squares
    expected = 25 / (200 - 25)
    assert abs(iou(a, c) - expected) < 1e-9
    assert iou(b, b) == 0.0


def test_bbox_margin_and_clamping() -> None:
    m = square_mask(32, 10, 20)
    assert bbox_with_margin(m, 0.0) == (10, 10, 20, 20)
    x0, y0, x1, y1 = bbox_with_margin(m, 0.5)
    assert (x0, y0, x1, y1) == (5, 5, 25, 25)
    full = np.ones((8, 8), dtype=bool)
    assert bbox_with_margin(full, 1.0) == (0, 0, 8, 8)
    with pytest.raises(ValueError):
        bbox_with_margin(np.zeros((4, 4), dtype=bool), 0.1)


def test_binarize_and_patch_coverage() -> None:
    m = binarize(np.array([[0.2, 0.8], [0.5, 0.4]], dtype=np.float32))
    assert m.tolist() == [[False, True], [True, False]]
    full = np.ones((16, 16), dtype=bool)
    cover = patch_coverage(full, 4, 4)
    assert cover.shape == (4, 4)
    assert np.allclose(cover, 1.0)
    empty = np.zeros((16, 16), dtype=bool)
    assert np.allclose(patch_coverage(empty, 4, 4), 0.0)


def test_load_mask_resizes_with_nearest_sampling_and_save_mask_round_trips(tmp_path: Path) -> None:
    mask = square_mask(8, 2, 6)
    save_mask(mask, tmp_path / "mask.png")
    loaded = load_mask(tmp_path / "mask.png")
    assert loaded.dtype == np.float32 and np.array_equal(binarize(loaded), mask)
    resized = load_mask(tmp_path / "mask.png", size=(4, 4))
    assert resized.shape == (4, 4) and set(np.unique(resized)) <= {0.0, 1.0}


class _PairScorer:
    """Scores the mean red channel; records the texts it saw."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def score(self, image: Image.Image, text: str) -> float:
        return self.score_many([image], [text], batch_size=1)[0]

    def score_many(self, images: list[Any], texts: list[str], *, batch_size: int) -> list[float]:
        self.calls.append(list(texts))
        return [float(np.asarray(image.convert("RGB"))[..., 0].mean()) for image in images]


def test_region_and_leakage_deltas_pair_crops_and_gray_outs() -> None:
    source = Image.new("RGB", (8, 8), (10, 0, 0))
    steered = Image.new("RGB", (8, 8), (10, 0, 0))
    steered.paste((200, 0, 0), (0, 0, 4, 4))
    bbox = (0, 0, 4, 4)
    dilated = square_mask(8, 0, 4)
    scorer = _PairScorer()
    assert region_delta(scorer, source, steered, bbox, "red") == 190.0
    assert leakage_delta(scorer, source, steered, dilated, "red") == 0.0
    assert np.asarray(gray_out(steered, dilated))[0, 0].tolist() == [127, 127, 127]
    assert batched_region_deltas(scorer, [source], [steered], [bbox], ["red"], batch_size=2) == [190.0]
    region, leakage = batched_region_and_leakage_deltas(
        scorer, [source], [steered], [bbox], [dilated], ["red"], batch_size=4
    )
    assert region == [190.0] and leakage == [0.0]
    with pytest.raises(ValueError, match="same length"):
        batched_region_deltas(scorer, [source], [], [bbox], ["red"], batch_size=1)


class _AbsDiff(nn.Module):
    def forward(self, a: Tensor, b: Tensor) -> Tensor:
        return (a - b).abs().mean(dim=1, keepdim=True)


def _lpips() -> LpipsOutside:
    metric = object.__new__(LpipsOutside)
    metric._device = "cpu"
    metric._metric = _AbsDiff()
    return metric


def test_outside_lpips_is_the_mask_weighted_mean_and_nan_when_empty() -> None:
    source = Image.new("RGB", (4, 4), (0, 0, 0))
    steered = Image.new("RGB", (4, 4), (0, 0, 0))
    steered.paste((255, 255, 255), (0, 0, 2, 4))
    outside = np.zeros((4, 4), dtype=bool)
    outside[:, :2] = True
    values = _lpips().outside_lpips_many([source, source], [steered, source], [outside, outside], batch_size=1)
    assert values == pytest.approx([2.0, 0.0])
    assert np.isnan(_lpips().outside_lpips(source, steered, np.zeros((4, 4), dtype=bool)))
    with pytest.raises(ValueError, match="same length"):
        _lpips().outside_lpips_many([source], [], [outside], batch_size=1)


def test_object_persistence() -> None:
    mask = square_mask(8, 2, 6)
    assert object_persistence(mask, None, 0.005) == {"object_found": None, "mask_iou": None}
    assert object_persistence(mask, mask, 0.005) == {"object_found": True, "mask_iou": 1.0}
    assert object_persistence(mask, np.zeros_like(mask), 0.005) == {"object_found": False, "mask_iou": 0.0}


def test_transformers_lazy_sam3_exports_are_resolved_by_attribute_access(monkeypatch: pytest.MonkeyPatch) -> None:
    loaded: dict[str, Any] = {}

    class Model:
        @classmethod
        def from_pretrained(cls, *_args: Any, **kwargs: Any) -> Model:
            loaded.update(kwargs)
            return cls()

        def to(self, _device: str) -> Model:
            return self

        def train(self, _mode: bool) -> Model:
            return self

        def __call__(self, **_inputs: Any) -> object:
            return object()

    class Inputs(dict[str, Any]):
        def to(self, _device: str) -> Inputs:
            return self

    class Processor:
        @classmethod
        def from_pretrained(cls, *_args: Any, **_kwargs: Any) -> Processor:
            return cls()

        def __call__(self, **_kwargs: Any) -> Inputs:
            return Inputs(original_sizes=torch.tensor([[4, 4]]))

        def post_process_instance_segmentation(self, *_args: Any, **kwargs: Any) -> list[dict[str, Tensor]]:
            return [
                {
                    "masks": torch.ones(1, 4, 4, dtype=torch.bfloat16),
                    "scores": torch.tensor([0.75], dtype=torch.bfloat16),
                }
                for _ in kwargs["target_sizes"]
            ]

    class LazyTransformers:
        def __getattr__(self, name: str) -> type:
            if name == "Sam3Model":
                return Model
            if name == "Sam3Processor":
                return Processor
            raise AttributeError(name)

    lazy = LazyTransformers()
    assert "Sam3Model" not in vars(lazy)
    monkeypatch.setitem(sys.modules, "transformers", lazy)
    segmenter = Sam3Segmenter(device="cpu", local_files_only=True)
    assert isinstance(segmenter._model, Model)
    assert loaded["dtype"] == torch.bfloat16 and loaded["local_files_only"] is True
    assert segmenter.segment(Image.new("RGB", (4, 4)), "object").all()
    masks = segmenter.segment_many(
        [Image.new("RGB", (4, 4)), Image.new("RGB", (4, 4))],
        ["first", "second"],
        batch_size=2,
    )
    assert len(masks) == 2 and all(mask.all() for mask in masks)


def test_union_of_passing_instances() -> None:
    m1 = np.zeros((4, 4))
    m1[0, 0] = 1
    m2 = np.zeros((4, 4))
    m2[3, 3] = 1
    m3 = np.zeros((4, 4))
    m3[1, 1] = 1
    masks = np.stack([m1, m2, m3])
    out = combine_instance_masks(masks, np.array([0.9, 0.6, 0.3]), 0.5)
    assert out[0, 0] and out[3, 3] and not out[1, 1]
    assert out.dtype == np.bool_


def test_empty_when_nothing_passes() -> None:
    masks = np.ones((2, 4, 4))
    out = combine_instance_masks(masks, np.array([0.1, 0.2]), 0.5)
    assert not out.any() and out.shape == (4, 4)


def test_empty_instance_list() -> None:
    out = combine_instance_masks(np.zeros((0, 4, 4)), np.array([]), 0.5)
    assert not out.any() and out.shape == (4, 4)


def test_soft_masks_binarized() -> None:
    soft = np.full((1, 2, 2), 0.6)
    out = combine_instance_masks(soft, np.array([0.9]), 0.5)
    assert out.all()


def test_bad_shape_raises() -> None:
    with pytest.raises(ValueError):
        combine_instance_masks(np.zeros((4, 4)), np.array([1.0]), 0.5)


def test_empty_masks_retry_ordered_fallback_prompts(monkeypatch: pytest.MonkeyPatch) -> None:
    segmenter = object.__new__(Sam3Segmenter)
    calls: list[list[str]] = []

    def fake_segment_many(_images: Any, concepts: list[str], *, batch_size: int) -> list[np.ndarray]:
        assert batch_size == 2
        calls.append(list(concepts))
        return [
            np.ones((4, 4), dtype=bool) if concept in {"dress", "beach umbrella"} else np.zeros((4, 4), dtype=bool)
            for concept in concepts
        ]

    monkeypatch.setattr(segmenter, "segment_many", fake_segment_many)
    masks, prompts = segmenter.segment_many_with_fallbacks(
        [Image.new("RGB", (4, 4)), Image.new("RGB", (4, 4))],
        ["parasol", "dress"],
        [("beach umbrella",), ()],
        batch_size=2,
    )

    assert all(mask.all() for mask in masks)
    assert prompts == ["beach umbrella", "dress"]
    assert calls == [["parasol", "dress"], ["beach umbrella"]]


def test_post_processing_falls_back_and_reports_missing_methods() -> None:
    segmenter = object.__new__(Sam3Segmenter)
    segmenter.score_threshold = 0.5
    segmenter.mask_threshold = 0.5
    segmenter._processor = SimpleNamespace(post_process_segmentation=lambda *_args, **_kwargs: {"masks": None})
    assert segmenter._post_process_many(object(), [Image.new("RGB", (2, 2))]) == [{"masks": None}]
    segmenter._processor = SimpleNamespace()
    with pytest.raises(RuntimeError, match="no known post-processing"):
        segmenter._post_process_many(object(), [Image.new("RGB", (2, 2))])


def test_siglip_scorer_batches_pairs_and_scores_normalized_cosines(monkeypatch: pytest.MonkeyPatch) -> None:
    loaded: dict[str, Any] = {}

    class Inputs(dict[str, Any]):
        def to(self, _device: str) -> Inputs:
            return self

    class Processor:
        @classmethod
        def from_pretrained(cls, model_id: str, **kwargs: Any) -> Processor:
            loaded["processor"] = (model_id, kwargs)
            return cls()

        def __call__(self, *, text: list[str], images: list[Any], return_tensors: str, padding: str) -> Inputs:
            assert (return_tensors, padding) == ("pt", "max_length") and len(text) == len(images)
            return Inputs(values=torch.tensor([float(np.asarray(image)[0, 0, 0]) for image in images]))

    class Model:
        @classmethod
        def from_pretrained(cls, model_id: str, **kwargs: Any) -> Model:
            loaded["model"] = (model_id, kwargs)
            return cls()

        def to(self, _device: str) -> Model:
            return self

        def train(self, _mode: bool) -> Model:
            return self

        def __call__(self, *, values: Tensor) -> SimpleNamespace:
            loaded.setdefault("batches", []).append(len(values))
            image = torch.stack([values, torch.ones_like(values)], dim=1)
            text = torch.tensor([[2.0, 0.0]]).expand(len(values), 2)
            return SimpleNamespace(image_embeds=image, text_embeds=text)

    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(AutoModel=Model, AutoProcessor=Processor))
    scorer = region_score.SiglipScorer(device="cpu", revision="rev", local_files_only=True)
    assert loaded["model"][1]["dtype"] == torch.bfloat16 and loaded["model"][1]["revision"] == "rev"
    images = [Image.new("RGB", (2, 2), (value, 0, 0)) for value in (0, 1, 3)]
    scores = scorer.score_many(images, ["a", "b", "c"], batch_size=2)
    assert loaded["batches"] == [2, 1]
    assert scores == pytest.approx([0.0, 1 / math.sqrt(2), 3 / math.sqrt(10)])
    assert scorer.score(images[1], "b") == pytest.approx(1 / math.sqrt(2))
    with pytest.raises(ValueError, match="same length"):
        scorer.score_many(images, ["a"], batch_size=1)
