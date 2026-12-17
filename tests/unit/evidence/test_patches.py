"""Crop encoding and embedding gathers (``dscope.evidence.patches``)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
from PIL import Image

from dscope.evaluate.crops import crop_token_patch as evaluate_crop_token_patch
from dscope.evidence.patches import crop_token_patch, encode_local_top_crops, gather_sample_embeddings
from dscope.evidence.tracking import FeatureTopTracker


class _SizeEncoder:
    def __init__(self) -> None:
        self.batch_sizes: list[int] = []

    def encode_images(self, images: Sequence[Any], *, batch_size: int) -> torch.Tensor:
        self.batch_sizes.append(batch_size)
        return torch.tensor([[float(image.width), float(image.height)] for image in images])


def test_patches_re_export_the_shared_crop_geometry() -> None:
    assert crop_token_patch is evaluate_crop_token_patch


def test_gather_sample_embeddings_clamps_missing_units() -> None:
    embeddings = torch.arange(6.0).reshape(3, 2)

    gathered = gather_sample_embeddings(embeddings, torch.tensor([[2, -1]]))

    assert gathered.tolist() == [[[4.0, 5.0], [0.0, 1.0]]]
    assert gather_sample_embeddings(embeddings, torch.empty(0, 2, dtype=torch.long)).shape == (0, 2, 2)


def test_encode_local_top_crops_encodes_positive_units_only() -> None:
    tracker = FeatureTopTracker(n_features=2, top_units=2, device=torch.device("cpu"))
    tracker.update(
        torch.tensor([[1.0, 0.0], [2.0, 0.0], [0.0, 3.0]]),
        sample_indices=torch.tensor([0, 1, 1]),
        token_indices=torch.tensor([0, 5, 15]),
    )
    images = [Image.new("RGB", (16, 16)), Image.new("RGB", (16, 16))]
    encoder = _SizeEncoder()

    embeddings = encode_local_top_crops(encoder, images, tracker.snapshot(), token_grid=(4, 4), batch_size=2)

    assert embeddings.shape == (2, 2, 2)
    assert embeddings[1, 1].tolist() == [0.0, 0.0]
    # Feature 0 top unit: token 5 (row 1, col 1) of image 1 -> box (0, 0, 14, 14).
    assert embeddings[0, 0].tolist() == [14.0, 14.0]
    assert encoder.batch_sizes == [2, 2]
