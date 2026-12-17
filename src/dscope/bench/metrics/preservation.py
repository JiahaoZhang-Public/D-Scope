"""Non-target preservation metrics.

- **LPIPS-out** (paper Sec. 4.3): perceptual distance restricted to the
  complement of the dilated region mask, as the mask-weighted mean of the
  spatial LPIPS (AlexNet) map.
- **Object persistence** (full protocol, not reported in the paper): the
  steered region mask must still exist and overlap the source mask.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from dscope.bench.metrics.masks import iou

__all__ = ["LpipsOutside", "object_persistence"]


class LpipsOutside:
    """Outside-mask spatial LPIPS; requires the ``bench`` extra (``lpips``)."""

    def __init__(self, net: str = "alex", device: str | None = None) -> None:
        import lpips
        import torch

        self._device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._metric: Any = lpips.LPIPS(net=net, spatial=True).to(self._device)
        self._metric.train(False)

    def _to_tensor(self, img: Any) -> Any:
        import torch

        arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
        t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
        return (t * 2.0 - 1.0).to(self._device)

    def _to_batch(self, images: Sequence[Any]) -> Any:
        import torch

        return torch.cat([self._to_tensor(image) for image in images], dim=0)

    def outside_lpips(self, source_img: Any, steered_img: Any, outside_bool: NDArray[np.bool_]) -> float:
        """Mean spatial LPIPS over pixels outside the dilated region mask."""
        return self.outside_lpips_many(
            [source_img],
            [steered_img],
            [outside_bool],
            batch_size=1,
        )[0]

    def outside_lpips_many(
        self,
        source_images: Sequence[Any],
        steered_images: Sequence[Any],
        outside_masks: Sequence[NDArray[np.bool_]],
        *,
        batch_size: int,
    ) -> list[float]:
        """Outside-mask LPIPS for aligned image pairs in batched forwards (NaN for an empty outside)."""
        import torch
        import torch.nn.functional as functional

        if not (len(source_images) == len(steered_images) == len(outside_masks)):
            raise ValueError("batched LPIPS inputs must have the same length")
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        values: list[float] = []
        for start in range(0, len(source_images), batch_size):
            sources = source_images[start : start + batch_size]
            steered = steered_images[start : start + batch_size]
            masks = outside_masks[start : start + batch_size]
            with torch.inference_mode():
                dist = self._metric(self._to_batch(sources), self._to_batch(steered))
            weight = torch.from_numpy(np.stack(masks).astype(np.float32))[:, None].to(self._device)
            if weight.shape[-2:] != dist.shape[-2:]:
                weight = functional.interpolate(weight, size=dist.shape[-2:], mode="nearest")
            denom = weight.sum(dim=(-2, -1)).squeeze(1)
            numerator = (dist * weight).sum(dim=(-2, -1)).squeeze(1)
            for num, den in zip(numerator.tolist(), denom.tolist(), strict=True):
                values.append(float("nan") if den == 0.0 else float(num / den))
        return values


def object_persistence(
    mask_src_bool: NDArray[np.bool_],
    mask_steered_bool: NDArray[np.bool_] | None,
    min_area_frac: float,
) -> dict[str, Any]:
    """Object persistence from source and (optional) steered region masks."""
    if mask_steered_bool is None:
        return {"object_found": None, "mask_iou": None}
    found = bool(mask_steered_bool.mean() >= min_area_frac)
    return {
        "object_found": found,
        "mask_iou": iou(mask_src_bool, mask_steered_bool) if found else 0.0,
    }
