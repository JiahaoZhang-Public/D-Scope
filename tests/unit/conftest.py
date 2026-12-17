"""Shared unit-test fixtures: a tiny shared activation cache, toy SAE checkpoints, a fake visual encoder."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from safetensors.torch import save_file

from dscope.evaluate.coherence import VisualEncoderConfig
from dscope.hub.digest import sha256_file
from dscope.sae.base import SAEType
from dscope.sae.checkpoint import save_checkpoint
from dscope.sae.factory import build_sae
from dscope.sae.normalize import ActivationNormalizer, NormalizerConfig

CACHE_IMAGES = 10
CACHE_TOKENS = 16
CACHE_DIM = 8


@dataclass
class FakeVisualEncoder:
    """Deterministic stand-in for SigLIP 2: normalized mean RGB of each crop plus a constant channel."""

    config: VisualEncoderConfig

    def encode_images(self, images: Sequence[Image.Image]) -> torch.Tensor:
        rows = []
        for image in images:
            mean = np.asarray(image.convert("RGB"), dtype=np.float64).mean(axis=(0, 1)) / 255.0
            rows.append(np.concatenate([mean, [0.25]]))
        embeddings = torch.from_numpy(np.stack(rows)).float()
        return torch.nn.functional.normalize(embeddings, dim=-1)


@pytest.fixture
def fake_encoder_config() -> dict[str, object]:
    """``VisualEncoderConfig`` mapping to pair with ``fake_visual_encoder``."""
    return {
        "name": "fake",
        "model_name": "example/fake-encoder",
        "revision": "0" * 40,
        "pooling": "image_features",
        "input_size": 4,
        "device": "cpu",
        "precision": "fp32",
        "batch_size": 4,
        "processor_backend": "pil",
    }


@pytest.fixture
def fake_visual_encoder() -> Callable[[VisualEncoderConfig], FakeVisualEncoder]:
    """Factory to monkeypatch in place of ``build_visual_encoder``."""
    return FakeVisualEncoder


@pytest.fixture
def activation_cache(tmp_path: Path) -> Path:
    """A complete ``e303-index-activation-cache.v1`` directory; returns its ``manifest.json``."""
    root = tmp_path / "cache"
    (root / "images").mkdir(parents=True)
    (root / "activation_shards").mkdir()
    generator = torch.Generator().manual_seed(0)
    activations = torch.randn(CACHE_IMAGES, CACHE_TOKENS, CACHE_DIM, generator=generator) + 0.5
    rng = np.random.default_rng(0)
    images = []
    for index in range(CACHE_IMAGES):
        relative = f"images/{index:06d}.png"
        Image.fromarray(rng.integers(0, 255, size=(32, 32, 3), dtype=np.uint8)).save(root / relative)
        images.append(
            {
                "sample_index": index,
                "prompt_id": f"p{index}",
                "prompt": f"prompt {index}",
                "generation_seed": 100 + index // 5,
                "image_path": relative,
            }
        )
    shards = []
    for start, stop in ((0, 5), (5, CACHE_IMAGES)):
        relative = f"activation_shards/{start:06d}.safetensors"
        save_file({"activations": activations[start:stop].to(torch.bfloat16).contiguous()}, str(root / relative))
        shards.append({"start": start, "count": stop - start, "path": relative, "sha256": sha256_file(root / relative)})
    manifest = {
        "record_schema": "e303-index-activation-cache.v1",
        "environment_id": "toy_env",
        "image_count": CACHE_IMAGES,
        "activation_shape_per_image": [CACHE_TOKENS, CACHE_DIM],
        "token_grid": [4, 4],
        "prompt_ids_sha256": "toy-prompt-ids",
        "images": images,
        "shards": shards,
    }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (root / "COMPLETE.json").write_text("{}\n", encoding="utf-8")
    return root / "manifest.json"


@pytest.fixture
def sae_checkpoint(tmp_path: Path) -> Callable[[SAEType, str], Path]:
    """Factory writing a toy ``[CACHE_DIM -> 2 * CACHE_DIM]`` SAE checkpoint of one family."""

    def build(family: SAEType, unit_id: str) -> Path:
        torch.manual_seed(1)
        sae = build_sae(sae_type=family, input_dim=CACHE_DIM, expansion_factor=2, decoder_unit_norm=True, top_k=3)
        normalizer = ActivationNormalizer(NormalizerConfig(type="rms"))
        normalizer.fit(torch.randn(64, CACHE_DIM) + 0.5)
        path = tmp_path / f"{unit_id}.pt"
        save_checkpoint(path, sae=sae, normalizer=normalizer, metadata={"unit_id": unit_id}, trainer_state={})
        return path

    return build
