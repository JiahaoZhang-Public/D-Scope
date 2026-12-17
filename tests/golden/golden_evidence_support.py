"""Fakes and toy-unit reconstruction for the ``evaluate``, ``evidence_index_retrieval`` and ``models_text`` groups.

The fakes re-implement the generator's stand-ins verbatim as specified in its
README ("Fakes"): ``PixelBlockEncoder`` (visual encoder), ``text_code`` and
``hashed_text_embedding`` (text encoder). Toy SAE units are rebuilt from the
parameters and normalizer tensors stored as case inputs, with the toy-scale
settings the generator used (``d_in`` 32, expansion 4, TopK 8, JumpReLU
initial L0 12, decoder unit norm).
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch import Tensor

from dscope.evaluate.coherence import VisualEncoderConfig
from dscope.sae.factory import SAEModel, build_sae
from dscope.sae.normalize import ActivationNormalizer, NormalizerConfig

D_IN = 32
EXPANSION = 4
N_LATENTS = D_IN * EXPANSION
TOP_K = 8
JUMPRELU_INITIAL_L0 = 12
FAKE_ENCODER_REVISION = "0" * 40

# (normalization id, NormalizerConfig type, center), as the generator names them.
NORMALIZATIONS: dict[str, tuple[str, str]] = {
    "none": ("none", "mean"),
    "rms": ("rms", "mean"),
    "layernorm_sqrt_d": ("layernorm_sqrt_d", "mean"),
    "mean_center_mean": ("mean_center", "mean"),
    "mean_center_geometric_median": ("mean_center", "geometric_median"),
}

_VOLATILE_MARKERS = ("seconds", "time", "per_second", "memory", "git_commit", "wandb", "_path", "path")


def block_means(array: np.ndarray, bins: int = 4) -> np.ndarray:
    """Mean of each cell of a ``bins x bins`` split (``np.array_split``) of an ``[H, W, C]`` array, float64."""
    rows = np.array_split(np.arange(array.shape[0]), bins)
    cols = np.array_split(np.arange(array.shape[1]), bins)
    out = np.zeros((bins, bins, array.shape[2]), dtype=np.float64)
    for i, row in enumerate(rows):
        for j, col in enumerate(cols):
            out[i, j] = array[row][:, col].astype(np.float64).mean(axis=(0, 1))
    return out


def pixel_encoder_mapping(name: str = "pixel_block") -> dict[str, Any]:
    """The ``VisualEncoderConfig`` mapping matching :class:`PixelBlockEncoder`."""
    return {
        "name": name,
        "model_name": "golden/pixel-block-encoder",
        "revision": FAKE_ENCODER_REVISION,
        "pooling": "cls",
        "input_size": 4,
        "device": "cpu",
        "precision": "fp32",
        "batch_size": 8,
        "processor_backend": "pil",
    }


class PixelBlockEncoder:
    """Fake frozen visual encoder: 4x4 block-mean RGB of the crop in [0, 1], flattened, plus 0.05 (48-dim)."""

    def __init__(self, name: str = "pixel_block") -> None:
        self.config = VisualEncoderConfig.from_mapping(pixel_encoder_mapping(name))

    def encode_images(self, images: Sequence[Image.Image]) -> Tensor:
        rows = []
        for image in images:
            array = np.asarray(image.convert("RGB"), dtype=np.uint8)
            rows.append((block_means(array) / 255.0).reshape(-1) + 0.05)
        return torch.from_numpy(np.stack(rows)).float()


def text_code(text: str) -> float:
    """Deterministic scalar in [0, 1) from the first 8 bytes of sha256(text)."""
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / float(1 << 64)


def hashed_text_embedding(text: str, dim: int) -> Tensor:
    """Fake text encoder: unnormalized float32 vector, ``N(0, 1)^dim * (0.5 + 2.5 * text_code(text))``."""
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "big"))
    scale = 0.5 + 2.5 * text_code(text)
    return torch.from_numpy(rng.standard_normal(dim) * scale).float()


def toy_sae(tensors: Mapping[str, Tensor], prefix: str, family: str) -> SAEModel:
    """Rebuild a toy SAE of ``family`` from ``{prefix}sae.*`` parameters."""
    sae = build_sae(
        sae_type=family,  # type: ignore[arg-type]
        input_dim=D_IN,
        expansion_factor=EXPANSION,
        decoder_unit_norm=True,
        top_k=TOP_K,
        jumprelu_initial_threshold=1e-3,
        jumprelu_bandwidth=1e-3,
        jumprelu_initial_l0=JUMPRELU_INITIAL_L0 if family == "jumprelu" else None,
    )
    state = {
        key.removeprefix(f"{prefix}sae."): value for key, value in tensors.items() if key.startswith(f"{prefix}sae.")
    }
    sae.load_state_dict(state)
    return sae


def toy_normalizer(tensors: Mapping[str, Tensor], prefix: str, norm_id: str) -> ActivationNormalizer:
    """Rebuild a fitted toy normalizer from ``{prefix}normalizer.*`` tensors."""
    norm_type, center = NORMALIZATIONS[norm_id]
    normalizer = ActivationNormalizer(NormalizerConfig(type=norm_type, center=center))  # type: ignore[arg-type]
    for name in ("mean", "scale", "raw_mean", "raw_std"):
        value = tensors.get(f"{prefix}normalizer.{name}")
        if value is not None:
            setattr(normalizer, name, value)
    return normalizer


def unit_config(family: str, norm_id: str) -> dict[str, Any]:
    """The toy multi-SAE unit mapping of the generator (``SAEUnitSpec.from_mapping`` input)."""
    norm_type, center = NORMALIZATIONS[norm_id]
    normalization: dict[str, Any] = {"type": norm_type}
    if norm_type == "mean_center":
        normalization["center"] = center
    return {
        "id": f"toy_model__layer_14__{norm_id}__{family}",
        "activation": {"layer": 14, "hook": "block_output"},
        "normalization": normalization,
        "sae": {
            "type": family,
            "expansion_factor": EXPANSION,
            "top_k": TOP_K,
            "auxk_coef": 1.0 / 32.0 if family == "topk" else 0.0,
            "sparsity_coefficient": {"topk": 0.0, "jumprelu": 1e-3, "vanilla_l1": 3e-3}[family],
            "decoder_unit_norm": True,
            "examples_until_dead": 128,
            "jumprelu_initial_l0": JUMPRELU_INITIAL_L0 if family == "jumprelu" else None,
            "jumprelu_threshold_calibration_tokens": 4096,
        },
        "training": {
            "steps": 5,
            "batch_size_tokens": 64,
            "lr": 1e-3,
            "seed": 0,
            "compute_dtype": "fp32",
            "optimizer_fused": False,
            "sparsity_warmup_steps": 2,
        },
        "checkpoint": {
            "every_steps": 2,
            "keep_optimizer": True,
            "best_keep_optimizer": False,
            "save_final": True,
            "save_best": True,
        },
    }


def strip_volatile(value: Any) -> Any:
    """Recursively drop timing, memory, git, W&B and filesystem-path keys, as the generator does."""
    if isinstance(value, Mapping):
        return {
            key: strip_volatile(item)
            for key, item in value.items()
            if not any(marker in str(key) for marker in _VOLATILE_MARKERS)
        }
    if isinstance(value, list | tuple):
        return [strip_volatile(item) for item in value]
    return value
