"""Text-grounded region segmentation with SAM 3: the benchmark's mask source.

The region mask of a case comes from promptable concept segmentation: the
model receives the realized image and the case's ``region_concept`` as a text
prompt, and the region mask is the **union of all instance masks whose score
passes the threshold** (a region word like "sneakers" legitimately selects
several instances; an empty union makes the case-seed invalid). When the
canonical prompt yields an empty mask, ordered fallback prompts from
``configs/paper/steering_benchmark/segmentation_aliases.yaml`` are tried.

:class:`Sam3Segmenter` is the implementation behind ``dscope bench masks``: a
batched bf16 SAM 3 wrapper. It is separate from
``dscope.steering.masks.Sam3Masker`` (single images at the model's default
precision), which serves interactive masked steering; the benchmark masks of
the paper were produced by this segmenter. SAM 3 needs the ``sam3`` extra and
is imported only when a segmenter is constructed.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

__all__ = ["DEFAULT_SEG_MODEL", "Sam3Segmenter", "combine_instance_masks", "save_mask"]

DEFAULT_SEG_MODEL = "facebook/sam3"


def combine_instance_masks(masks: NDArray[Any], scores: NDArray[Any], score_threshold: float) -> NDArray[np.bool_]:
    """Union of instance masks with score >= threshold (protocol rule).

    masks: [N, H, W] (bool or float in [0,1]); scores: [N].
    Returns a bool [H, W] mask; all-false when nothing passes.
    """
    if masks.ndim != 3:
        raise ValueError(f"expected [N,H,W] masks, got shape {masks.shape}")
    binary = masks >= 0.5 if masks.dtype != np.bool_ else masks
    keep = np.asarray(scores) >= score_threshold
    if masks.shape[0] == 0 or not keep.any():
        return np.zeros(masks.shape[1:], dtype=bool)
    return np.asarray(binary[keep].any(axis=0), dtype=np.bool_)


class Sam3Segmenter:
    """Reference SAM 3 wrapper (requires a Transformers release with SAM 3 support, the ``sam3`` extra)."""

    def __init__(
        self,
        model_id: str = DEFAULT_SEG_MODEL,
        device: str | None = None,
        score_threshold: float = 0.5,
        mask_threshold: float = 0.5,
        revision: str | None = None,
        dtype: str = "bfloat16",
        cache_dir: str | None = None,
        local_files_only: bool = False,
    ) -> None:
        import torch
        import transformers

        sam3_model_cls: Any = getattr(transformers, "Sam3Model")  # noqa: B009 - optional, may be absent
        sam3_processor_cls: Any = getattr(transformers, "Sam3Processor")  # noqa: B009 - optional, may be absent

        self.model_id = model_id
        self.score_threshold = score_threshold
        self.mask_threshold = mask_threshold
        self._device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        load_kwargs: dict[str, Any] = {
            "revision": revision,
            "cache_dir": cache_dir,
            "local_files_only": local_files_only,
        }
        self._processor: Any = sam3_processor_cls.from_pretrained(model_id, **load_kwargs)
        self._model: Any = sam3_model_cls.from_pretrained(
            model_id,
            dtype=getattr(torch, dtype),
            **load_kwargs,
        ).to(self._device)
        # ``train(False)`` puts the module in inference mode (identical to the ``eval`` method).
        self._model.train(False)

    def segment(self, image: Any, concept: str) -> NDArray[np.bool_]:
        """Bool [H, W] region mask for a text concept on one PIL image."""
        return self.segment_many([image], [concept], batch_size=1)[0]

    def segment_many(
        self,
        images: Sequence[Any],
        concepts: Sequence[str],
        *,
        batch_size: int,
    ) -> list[NDArray[np.bool_]]:
        """Segment aligned image-concept requests with batched SAM 3 forwards."""
        import torch

        if len(images) != len(concepts):
            raise ValueError("images and concepts must have the same length")
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        masks_out: list[NDArray[np.bool_]] = []
        for start in range(0, len(images), batch_size):
            image_chunk = [image.convert("RGB") for image in images[start : start + batch_size]]
            concept_chunk = list(concepts[start : start + batch_size])
            inputs = self._processor(
                images=image_chunk,
                text=concept_chunk,
                return_tensors="pt",
            ).to(self._device)
            with torch.inference_mode():
                outputs = self._model(**inputs)
            results = self._post_process_many(outputs, image_chunk)
            for image, result in zip(image_chunk, results, strict=True):
                masks = result.get("masks")
                scores = result.get("scores")
                if masks is None or scores is None or len(masks) == 0:
                    masks_out.append(np.zeros((image.height, image.width), dtype=bool))
                    continue
                masks_array = masks.float().cpu().numpy() if hasattr(masks, "cpu") else np.asarray(masks)
                scores_array = (
                    scores.float().cpu().numpy() if hasattr(scores, "cpu") else np.asarray(scores, dtype=np.float32)
                )
                masks_out.append(combine_instance_masks(masks_array, scores_array, self.score_threshold))
        return masks_out

    def segment_many_with_fallbacks(
        self,
        images: Sequence[Any],
        concepts: Sequence[str],
        fallback_concepts: Sequence[Sequence[str]],
        *,
        batch_size: int,
    ) -> tuple[list[NDArray[np.bool_]], list[str]]:
        """Retry empty masks with ordered, semantically equivalent prompts."""
        if len(images) != len(fallback_concepts):
            raise ValueError("images and fallback_concepts must have the same length")
        masks = self.segment_many(images, concepts, batch_size=batch_size)
        used_concepts = list(concepts)
        rounds = max((len(values) for values in fallback_concepts), default=0)
        for round_index in range(rounds):
            pending = [
                index
                for index, (mask, values) in enumerate(zip(masks, fallback_concepts, strict=True))
                if not mask.any() and round_index < len(values)
            ]
            if not pending:
                break
            prompts = [fallback_concepts[index][round_index] for index in pending]
            retried = self.segment_many(
                [images[index] for index in pending],
                prompts,
                batch_size=batch_size,
            )
            for index, prompt, mask in zip(pending, prompts, retried, strict=True):
                if mask.any():
                    masks[index] = mask
                    used_concepts[index] = prompt
        return masks, used_concepts

    def _post_process_many(self, outputs: Any, images: Sequence[Any]) -> list[dict[str, Any]]:
        target_sizes = [(image.height, image.width) for image in images]
        candidates = (
            "post_process_instance_segmentation",
            "post_process_grounded_segmentation",
            "post_process_segmentation",
        )
        for name in candidates:
            fn = getattr(self._processor, name, None)
            if fn is None:
                continue
            result = fn(
                outputs, threshold=self.score_threshold, mask_threshold=self.mask_threshold, target_sizes=target_sizes
            )
            if isinstance(result, (list, tuple)):
                if len(result) != len(images):
                    raise RuntimeError("SAM3 post-processing returned the wrong batch size")
                return list(result)
            if len(images) == 1:
                return [result]
            raise RuntimeError("SAM3 post-processing did not return per-image results")
        available = [m for m in dir(self._processor) if m.startswith("post_process")]
        raise RuntimeError(
            f"no known post-processing method on {type(self._processor).__name__}; available: {available}"
        )


def save_mask(mask_bool: NDArray[np.bool_], path: str | Path) -> None:
    """Save a bool mask as an ``L`` PNG (white = region)."""
    from PIL import Image

    Image.fromarray((mask_bool.astype(np.uint8)) * 255, mode="L").save(path)
