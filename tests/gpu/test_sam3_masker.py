"""SAM 3 text-prompt masks on a synthetic image (replaces the legacy local SAM 3 smoke script).

Needs the ``sam3`` extra, a CUDA device, ``DSCOPE_SAM3_SMOKE=1`` and access to
the gated ``facebook/sam3`` weights (local Hugging Face cache or a token).
"""

from __future__ import annotations

import os

import pytest
import torch
from PIL import Image, ImageDraw

from dscope.steering.masks import Sam3Masker, mask_image_to_token_mask

pytestmark = [pytest.mark.gpu, pytest.mark.slow, pytest.mark.network]

SQUARE = (96, 96, 320, 360)


def _synthetic_image() -> Image.Image:
    image = Image.new("RGB", (768, 512), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle(SQUARE, fill=(220, 30, 30), outline=(80, 0, 0), width=6)
    draw.ellipse((430, 130, 650, 350), fill=(40, 110, 220), outline=(0, 20, 80), width=6)
    return image


def test_sam3_masks_the_queried_object(cuda_device: str) -> None:
    if os.environ.get("DSCOPE_SAM3_SMOKE") != "1":
        pytest.skip("set DSCOPE_SAM3_SMOKE=1 to run the SAM 3 smoke")
    image = _synthetic_image()
    masker = Sam3Masker(device=cuda_device, config={"model_id": "facebook/sam3"})

    mask = masker.mask(image, "red square")

    assert mask.mode == "L"
    assert mask.size == image.size
    pixels = torch.tensor(list(mask.getdata()), dtype=torch.float32).reshape(image.size[1], image.size[0]) > 0
    assert int(pixels.sum()) > 0
    left, top, right, bottom = SQUARE
    inside = int(pixels[top : bottom + 1, left : right + 1].sum())
    assert inside / int(pixels.sum()) > 0.9
    token_mask = mask_image_to_token_mask(mask, token_count=24 * 16, token_grid="16x24")
    assert 0 < int(token_mask.sum()) < token_mask.numel()
