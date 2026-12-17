"""Embedding-based image-text scoring with SigLIP 2 (Region SigLIP Delta, paper Sec. 4.3).

- **Region delta**: image-text agreement of the target concept on the
  bounding-box crop of the source region mask (with a margin), steered minus
  source. Whole-image scores barely move for local edits.
- **Leakage delta** (full protocol, not reported in the paper): the same text
  scored on the image with the dilated region neutralized to gray, so only
  outside-region content can drive the score.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "RegionScorer",
    "SiglipScorer",
    "batched_region_and_leakage_deltas",
    "batched_region_deltas",
    "gray_out",
    "leakage_delta",
    "region_delta",
]


class RegionScorer(Protocol):
    """Pairwise image-text scores (``SiglipScorer`` or a test double)."""

    def score(self, image: Any, text: str) -> float:
        """Score one image against one text."""

    def score_many(self, images: Sequence[Any], texts: Sequence[str], *, batch_size: int) -> list[float]:
        """Score aligned image-text pairs in batches."""


class SiglipScorer:
    """Revision-locked SigLIP 2 image-text cosine scorer (bf16 by default)."""

    def __init__(
        self,
        model_id: str = "google/siglip2-so400m-patch16-384",
        device: str | None = None,
        revision: str | None = None,
        dtype: str = "bfloat16",
        cache_dir: str | None = None,
        local_files_only: bool = False,
    ) -> None:
        import torch
        from transformers import AutoModel, AutoProcessor

        self.model_id = model_id
        self._device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        load_kwargs: dict[str, Any] = {
            "revision": revision,
            "cache_dir": cache_dir,
            "local_files_only": local_files_only,
        }
        self._processor: Any = AutoProcessor.from_pretrained(model_id, **load_kwargs)  # type: ignore[no-untyped-call]
        model: Any = AutoModel.from_pretrained(model_id, dtype=getattr(torch, dtype), **load_kwargs)
        self._model: Any = model.to(self._device)
        # ``train(False)`` puts the module in inference mode (identical to the ``eval`` method).
        self._model.train(False)

    def score(self, image: Any, text: str) -> float:
        """Cosine similarity between normalized image and text embeddings."""
        return self.score_many([image], [text], batch_size=1)[0]

    def score_many(
        self,
        images: Sequence[Any],
        texts: Sequence[str],
        *,
        batch_size: int,
    ) -> list[float]:
        """Pairwise image-text cosine scores with batched model forwards."""
        import torch

        if len(images) != len(texts):
            raise ValueError("images and texts must have the same length")
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        scores: list[float] = []
        for start in range(0, len(images), batch_size):
            image_chunk = images[start : start + batch_size]
            text_chunk = texts[start : start + batch_size]
            inputs = self._processor(
                text=list(text_chunk),
                images=[image.convert("RGB") for image in image_chunk],
                return_tensors="pt",
                padding="max_length",
            ).to(self._device)
            with torch.inference_mode():
                out = self._model(**inputs)
            image_embeds = out.image_embeds / out.image_embeds.norm(dim=-1, keepdim=True)
            text_embeds = out.text_embeds / out.text_embeds.norm(dim=-1, keepdim=True)
            scores.extend(float(value) for value in (image_embeds * text_embeds).sum(dim=-1).tolist())
        return scores


def region_delta(
    scorer: RegionScorer,
    source_img: Any,
    steered_img: Any,
    bbox: tuple[int, int, int, int],
    text: str,
) -> float:
    """S(crop(steered), text) - S(crop(source), text) on the shared bbox."""
    return scorer.score(steered_img.crop(bbox), text) - scorer.score(source_img.crop(bbox), text)


def gray_out(img: Any, mask_bool: NDArray[np.bool_]) -> Any:
    """Copy of ``img`` with the masked pixels set to gray 127."""
    from PIL import Image

    arr = np.asarray(img.convert("RGB")).copy()
    arr[mask_bool] = 127
    return Image.fromarray(arr)


def leakage_delta(
    scorer: RegionScorer,
    source_img: Any,
    steered_img: Any,
    dilated_mask: NDArray[np.bool_],
    text: str,
) -> float:
    """Target-concept score delta with the (dilated) region neutralized.

    Positive values mean the requested concept leaked outside the region.
    """
    src = gray_out(source_img, dilated_mask)
    ste = gray_out(steered_img, dilated_mask)
    return scorer.score(ste, text) - scorer.score(src, text)


def batched_region_deltas(
    scorer: RegionScorer,
    source_images: Sequence[Any],
    steered_images: Sequence[Any],
    bboxes: Sequence[tuple[int, int, int, int]],
    texts: Sequence[str],
    *,
    batch_size: int,
) -> list[float]:
    """Compute only the registered regional SigLIP delta."""
    lengths = {len(source_images), len(steered_images), len(bboxes), len(texts)}
    if len(lengths) != 1:
        raise ValueError("batched regional SigLIP inputs must have the same length")
    images: list[Any] = []
    paired_texts: list[str] = []
    for source, steered, bbox, text in zip(source_images, steered_images, bboxes, texts, strict=True):
        images.extend((steered.crop(bbox), source.crop(bbox)))
        paired_texts.extend((text, text))
    scores = scorer.score_many(images, paired_texts, batch_size=batch_size)
    return [scores[index] - scores[index + 1] for index in range(0, len(scores), 2)]


def batched_region_and_leakage_deltas(
    scorer: RegionScorer,
    source_images: Sequence[Any],
    steered_images: Sequence[Any],
    bboxes: Sequence[tuple[int, int, int, int]],
    dilated_masks: Sequence[NDArray[np.bool_]],
    texts: Sequence[str],
    *,
    batch_size: int,
) -> tuple[list[float], list[float]]:
    """Compute both SigLIP deltas while batching all image-text pairs."""
    lengths = {len(source_images), len(steered_images), len(bboxes), len(dilated_masks), len(texts)}
    if len(lengths) != 1:
        raise ValueError("batched SigLIP inputs must have the same length")
    images: list[Any] = []
    paired_texts: list[str] = []
    for source, steered, bbox, mask, text in zip(
        source_images,
        steered_images,
        bboxes,
        dilated_masks,
        texts,
        strict=True,
    ):
        images.extend(
            (
                steered.crop(bbox),
                source.crop(bbox),
                gray_out(steered, mask),
                gray_out(source, mask),
            )
        )
        paired_texts.extend((text, text, text, text))
    scores = scorer.score_many(images, paired_texts, batch_size=batch_size)
    region = [scores[index] - scores[index + 1] for index in range(0, len(scores), 4)]
    leakage = [scores[index + 2] - scores[index + 3] for index in range(0, len(scores), 4)]
    return region, leakage
