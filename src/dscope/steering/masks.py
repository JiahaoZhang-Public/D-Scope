"""Region masks for masked steering: token-grid resolution, pixel -> token masks, SAM 3 text-prompt masks.

Masked steering restricts an intervention to the visual tokens inside a region
of interest. A binary mask image is box-downsampled to the token grid; the
optional :class:`Sam3Masker` produces that mask image from a text query. SAM 3
needs the ``sam3`` extra (a Transformers release exposing ``Sam3Model`` and
``Sam3Processor``) and is imported only when a masker is constructed.
"""

from __future__ import annotations

import math
import os
from collections.abc import Mapping, Sequence
from typing import Any

import torch
from PIL import Image
from torch import Tensor

__all__ = ["Sam3Masker", "mask_image_to_token_mask", "resolve_token_grid"]

_SAM3_IMPORT_HINT = (
    "Sam3Masker requires a Transformers build that exposes Sam3Model and Sam3Processor. "
    "Install the optional SAM3 dependency with `pip install -e '.[sam3]'` or a released "
    "Transformers version that includes SAM3."
)


def resolve_token_grid(token_count: int, token_grid: str | int | Sequence[int] | None) -> tuple[int, int]:
    """Resolve a visual token grid as ``(height, width)``.

    A list grid raises ``TypeError`` (it is tested for membership in a set
    before the sequence branch); pass a tuple instead.
    """
    if token_count <= 0:
        raise ValueError("token_count must be positive")
    if token_grid in {None, "auto"}:
        side = int(round(math.sqrt(token_count)))
        if side * side != token_count:
            raise ValueError(f"cannot infer square token grid for {token_count} tokens")
        return side, side
    if isinstance(token_grid, int):
        if token_grid * token_grid != token_count:
            raise ValueError(f"token_grid={token_grid} does not match {token_count} tokens")
        return token_grid, token_grid
    if isinstance(token_grid, str):
        parts = token_grid.lower().replace("x", ",").split(",")
        if len(parts) != 2:
            raise ValueError("token_grid must be 'auto', an int, or '<height>x<width>'")
        height, width = int(parts[0]), int(parts[1])
    else:
        if token_grid is None:
            raise ValueError("token_grid sequence cannot be None")
        if len(token_grid) != 2:
            raise ValueError("token_grid sequence must have two entries")
        height, width = int(token_grid[0]), int(token_grid[1])
    if height * width != token_count:
        raise ValueError(f"token_grid={height}x{width} does not match {token_count} tokens")
    return height, width


def mask_image_to_token_mask(
    mask_image: Any,
    *,
    token_count: int,
    token_grid: str | int | Sequence[int] | None = "auto",
    threshold: float = 0.5,
) -> Tensor:
    """Downsample a binary mask image to a flattened visual-token mask."""
    grid_h, grid_w = resolve_token_grid(token_count, token_grid)
    image = mask_image.convert("L") if hasattr(mask_image, "convert") else Image.open(mask_image).convert("L")
    resized = image.resize((grid_w, grid_h), Image.Resampling.BOX)
    values = torch.tensor(list(resized.getdata()), dtype=torch.float32) / 255.0
    return values >= float(threshold)


class Sam3Masker:
    """Lazy SAM3 text-prompt segmenter for single images.

    Requires a Transformers build exposing ``Sam3Model`` / ``Sam3Processor``
    (``pip install -e '.[sam3]'``). The model is loaded on construction.
    """

    def __init__(self, *, device: str, config: Mapping[str, Any] | None = None) -> None:
        config = dict(config or {})
        try:
            import transformers
        except ImportError as exc:
            raise ImportError(_SAM3_IMPORT_HINT) from exc
        try:
            sam3_model_cls = getattr(transformers, "Sam3Model")  # noqa: B009 - optional, may be absent
            sam3_processor_cls = getattr(transformers, "Sam3Processor")  # noqa: B009 - optional, may be absent
        except AttributeError as exc:
            raise ImportError(_SAM3_IMPORT_HINT) from exc

        self.threshold = float(config.get("threshold", 0.5))
        self.mask_threshold = float(config.get("mask_threshold", 0.5))
        if not 0.0 <= self.threshold <= 1.0:
            raise ValueError("SAM3 detection threshold must lie in [0, 1]")
        if not 0.0 <= self.mask_threshold <= 1.0:
            raise ValueError("SAM3 mask threshold must lie in [0, 1]")
        self.device = torch.device(str(config.get("device", device)))
        model_id = str(config.get("model_id", "facebook/sam3"))
        token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
        kwargs = {"token": token} if token else {}
        revision = config.get("revision")
        if revision is not None:
            kwargs["revision"] = str(revision)
        loaded = sam3_model_cls.from_pretrained(model_id, **kwargs).to(self.device)
        # Inference mode; ``nn.Module.train(False)`` is what ``Module.eval()`` calls.
        loaded.train(False)
        self.model: Any = loaded
        self.processor: Any = sam3_processor_cls.from_pretrained(model_id, **kwargs)

    @torch.no_grad()
    def mask(self, image: Any, query: str, *, threshold: float | None = None) -> Image.Image:
        """Return a binary mask image (``L`` mode) for ``query`` in ``image``."""
        detection_threshold = self.threshold if threshold is None else float(threshold)
        if not 0.0 <= detection_threshold <= 1.0:
            raise ValueError("SAM3 detection threshold must lie in [0, 1]")
        inputs = self.processor(images=image, text=query, return_tensors="pt").to(self.device)
        outputs = self.model(**inputs)
        results = self.processor.post_process_instance_segmentation(
            outputs,
            threshold=detection_threshold,
            mask_threshold=self.mask_threshold,
            target_sizes=inputs.get("original_sizes").tolist(),
        )[0]
        masks = results.get("masks")
        if masks is None or len(masks) == 0:
            return Image.new("L", image.size, 0)
        masks = torch.as_tensor(masks).bool().detach().cpu()
        union = masks.any(dim=0)
        mask_image = Image.fromarray((union.numpy().astype("uint8") * 255), mode="L")
        return mask_image.resize(image.size, Image.Resampling.NEAREST)
