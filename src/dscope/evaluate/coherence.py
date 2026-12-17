"""Semantic coherence of SAE features: frozen visual encoders scored on top unique-image crops.

For each feature, the evaluator keeps the top positive activation of at most one
token per generated image, crops the token-centred patch
(``dscope.evaluate.crops``), encodes the crops with one or more frozen visual
encoders and reports the unweighted mean pairwise cosine of the L2-normalised
embeddings. Features without the required number of unique images are marked
ineligible rather than imputed.

``TransformersVisualEncoder`` is also the SigLIP 2 image encoder of the feature
catalog and index (``dscope.evidence.encoders`` re-exports it).
"""

from __future__ import annotations

import math
import os
from collections import OrderedDict, defaultdict
from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

import torch
import torch.nn.functional as functional
from PIL import Image
from torch import Tensor

from dscope.evaluate.crops import crop_token_patch

__all__ = [
    "FeatureEvidence",
    "InferencePrecision",
    "ProcessorBackend",
    "TransformersVisualEncoder",
    "VisualEncoder",
    "VisualEncoderConfig",
    "VisualPooling",
    "build_visual_encoder",
    "crop_rule_metadata",
    "evaluate_semantic_coherence",
    "mean_pairwise_cosine",
    "select_unique_image_evidence",
    "summarize_feature_scores",
]

VisualPooling = Literal["cls", "image_features"]
InferencePrecision = Literal["bf16", "fp32"]
ProcessorBackend = Literal["torchvision", "pil"]


@dataclass(frozen=True)
class VisualEncoderConfig:
    """Immutable visual-encoder specification for semantic coherence."""

    name: str
    model_name: str
    revision: str
    pooling: VisualPooling
    input_size: int
    device: str = "cuda"
    precision: InferencePrecision = "bf16"
    batch_size: int = 32
    processor_backend: ProcessorBackend = "torchvision"
    local_files_only: bool = False

    def __post_init__(self) -> None:
        if not self.name.strip() or not self.model_name.strip():
            raise ValueError("visual encoder name and model_name must not be empty")
        if len(self.revision) != 40 or any(character not in "0123456789abcdef" for character in self.revision):
            raise ValueError("visual encoder revision must be a full 40-character lowercase git SHA")
        if self.pooling not in ("cls", "image_features"):
            raise ValueError(f"unsupported visual pooling: {self.pooling}")
        if self.input_size <= 0 or self.batch_size <= 0:
            raise ValueError("visual encoder input_size and batch_size must be positive")
        if self.precision not in ("bf16", "fp32"):
            raise ValueError(f"unsupported visual encoder precision: {self.precision}")
        if self.processor_backend not in ("torchvision", "pil"):
            raise ValueError(f"unsupported visual processor backend: {self.processor_backend}")

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> VisualEncoderConfig:
        """Build a validated encoder config from YAML-like data."""
        return cls(
            name=str(mapping["name"]),
            model_name=str(mapping["model_name"]),
            revision=str(mapping["revision"]),
            pooling=str(mapping["pooling"]),  # type: ignore[arg-type]
            input_size=int(mapping["input_size"]),
            device=str(mapping.get("device", "cuda")),
            precision=str(mapping.get("precision", "bf16")),  # type: ignore[arg-type]
            batch_size=int(mapping.get("batch_size", 32)),
            processor_backend=str(mapping.get("processor_backend", "torchvision")),  # type: ignore[arg-type]
            local_files_only=bool(mapping.get("local_files_only", False)),
        )

    def as_dict(self) -> dict[str, Any]:
        """Return a serializable encoder specification."""
        return asdict(self)


class VisualEncoder(Protocol):
    """Image-only embedding interface used by the evaluator."""

    config: VisualEncoderConfig

    def encode_images(self, images: Sequence[Image.Image]) -> Tensor:
        """Return L2-normalized FP32 CPU embeddings shaped ``[items, dim]``."""
        ...


class TransformersVisualEncoder:
    """Frozen Hugging Face visual encoder with explicit pooling and precision."""

    def __init__(self, config: VisualEncoderConfig) -> None:
        from transformers import AutoImageProcessor, AutoModel
        from transformers import __version__ as transformers_version

        self.config = config
        self.device = torch.device(config.device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(f"CUDA is required by visual encoder {config.name!r}")
        if config.precision == "bf16" and self.device.type == "cuda" and not torch.cuda.is_bf16_supported():
            raise RuntimeError(f"BF16 is not supported by the selected CUDA device for {config.name!r}")
        self.compute_dtype = torch.bfloat16 if config.precision == "bf16" else torch.float32
        load_kwargs: dict[str, Any] = {
            "revision": config.revision,
            "local_files_only": config.local_files_only,
        }
        token = os.environ.get("HF_TOKEN")
        if token:
            load_kwargs["token"] = token
        major_version = int(transformers_version.split(".", maxsplit=1)[0])
        processor_kwargs: dict[str, Any]
        if major_version >= 5:
            processor_kwargs = {"backend": config.processor_backend}
        else:
            processor_kwargs = {"use_fast": config.processor_backend == "torchvision"}
        load_processor: Callable[..., Any] = AutoImageProcessor.from_pretrained
        self.processor = load_processor(config.model_name, **processor_kwargs, **load_kwargs)
        processor_size = getattr(self.processor, "size", None)
        if isinstance(processor_size, Mapping):
            declared = {
                int(value)
                for key, value in processor_size.items()
                if key in {"height", "width", "shortest_edge"} and isinstance(value, int | float)
            }
            if declared and declared != {config.input_size}:
                raise ValueError(
                    f"visual encoder {config.name!r} processor size {sorted(declared)} "
                    f"does not match locked input_size={config.input_size}"
                )
        try:
            model: Any = AutoModel.from_pretrained(
                config.model_name,
                dtype=self.compute_dtype,
                **load_kwargs,
            )
        except OSError as exc:
            raise RuntimeError(
                f"unable to load frozen visual encoder {config.model_name}@{config.revision}; "
                "confirm model access and local authentication"
            ) from exc
        # ``train(False)`` puts the module in inference mode (identical to the ``eval`` method).
        self.model: Any = model.to(self.device).train(False)

    @torch.inference_mode()
    def encode_images(self, images: Sequence[Image.Image]) -> Tensor:
        """Encode images and normalize embeddings in FP32."""
        outputs: list[Tensor] = []
        for start in range(0, len(images), self.config.batch_size):
            batch = list(images[start : start + self.config.batch_size])
            inputs = self.processor(images=batch, return_tensors="pt")
            pixel_values = inputs["pixel_values"].to(device=self.device, dtype=self.compute_dtype)
            with self._autocast_context():
                if self.config.pooling == "cls":
                    model_output = self.model(pixel_values=pixel_values)
                    hidden = getattr(model_output, "last_hidden_state", None)
                    if not isinstance(hidden, Tensor) or hidden.ndim != 3:
                        raise TypeError("CLS pooling requires model output last_hidden_state [batch, tokens, dim]")
                    embeddings = hidden[:, 0]
                else:
                    get_image_features = getattr(self.model, "get_image_features", None)
                    if not callable(get_image_features):
                        raise TypeError("image_features pooling requires model.get_image_features")
                    image_output = get_image_features(pixel_values=pixel_values)
                    if isinstance(image_output, Tensor):
                        embeddings = image_output
                    else:
                        pooled = getattr(image_output, "pooler_output", None)
                        if not isinstance(pooled, Tensor):
                            pooled = getattr(image_output, "image_embeds", None)
                        if not isinstance(pooled, Tensor):
                            raise TypeError("image_features pooling requires a tensor, pooler_output, or image_embeds")
                        embeddings = pooled
            outputs.append(functional.normalize(embeddings.float(), dim=-1).cpu())
        return torch.cat(outputs, dim=0) if outputs else torch.empty(0, 0, dtype=torch.float32)

    def _autocast_context(self) -> Any:
        if self.device.type != "cuda" or self.config.precision == "fp32":
            return nullcontext()
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)


@dataclass(frozen=True)
class FeatureEvidence:
    """Top unique-image evidence rows selected for one SAE feature."""

    feature_index: int
    rows: tuple[dict[str, Any], ...]
    unique_image_count: int
    eligible: bool


def select_unique_image_evidence(
    rows: Sequence[Mapping[str, Any]],
    *,
    top_units: int = 64,
    feature_count: int | None = None,
    feature_indices: Sequence[int] | None = None,
) -> list[FeatureEvidence]:
    """Select top positive evidence with at most one patch per generated image."""
    if top_units <= 1:
        raise ValueError("top_units must be greater than one")
    if feature_count is not None and feature_count <= 0:
        raise ValueError("feature_count must be positive when provided")
    if feature_count is not None and feature_indices is not None:
        raise ValueError("feature_count and feature_indices are mutually exclusive")
    explicit_indices: tuple[int, ...] | None = None
    if feature_indices is not None:
        explicit_indices = tuple(int(value) for value in feature_indices)
        if not explicit_indices or len(set(explicit_indices)) != len(explicit_indices):
            raise ValueError("feature_indices must be non-empty and unique")
        if any(value < 0 for value in explicit_indices):
            raise ValueError("feature_indices must be non-negative")
    grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for raw in rows:
        feature_index = int(raw["feature_index"])
        activation = float(raw["activation"])
        if not math.isfinite(activation) or activation <= 0:
            continue
        row = dict(raw)
        row["feature_index"] = feature_index
        row["activation"] = activation
        grouped[feature_index].append(row)

    if feature_count is not None:
        unexpected = sorted(feature_index for feature_index in grouped if not 0 <= feature_index < feature_count)
        if unexpected:
            raise ValueError(f"manifest contains feature IDs outside [0, {feature_count}): {unexpected[:8]}")
    if explicit_indices is not None:
        unexpected = sorted(set(grouped) - set(explicit_indices))
        if unexpected:
            raise ValueError(f"manifest contains feature IDs outside explicit feature_indices: {unexpected[:8]}")

    evidence: list[FeatureEvidence] = []
    selected_indices: Sequence[int]
    if explicit_indices is not None:
        selected_indices = explicit_indices
    elif feature_count is not None:
        selected_indices = range(feature_count)
    else:
        selected_indices = sorted(grouped)
    for feature_index in selected_indices:
        ordered = sorted(
            grouped[feature_index],
            key=lambda row: (
                -float(row["activation"]),
                str(row.get("generated_image_id", row.get("sample_index", ""))),
                int(row.get("token_index", -1)),
            ),
        )
        selected: list[dict[str, Any]] = []
        seen_images: set[str] = set()
        for row in ordered:
            image_id = str(row.get("generated_image_id", row.get("sample_index", "")))
            if not image_id or image_id in seen_images:
                continue
            seen_images.add(image_id)
            selected.append(row)
            if len(selected) == top_units:
                break
        evidence.append(
            FeatureEvidence(
                feature_index=feature_index,
                rows=tuple(selected),
                unique_image_count=len(selected),
                eligible=len(selected) == top_units,
            )
        )
    return evidence


def mean_pairwise_cosine(embeddings: Tensor, *, expected_units: int = 64) -> float:
    """Compute the unweighted mean cosine over all unordered embedding pairs."""
    if embeddings.ndim != 2:
        raise ValueError("embeddings must have shape [units, dim]")
    if embeddings.shape[0] != expected_units:
        raise ValueError(f"expected exactly {expected_units} embeddings, got {embeddings.shape[0]}")
    if embeddings.shape[1] <= 0 or not torch.isfinite(embeddings).all():
        raise ValueError("embeddings must contain finite vectors with a positive feature dimension")
    normalized = functional.normalize(embeddings.float(), dim=-1)
    summed = normalized.sum(dim=0)
    numerator = summed.square().sum() - float(expected_units)
    denominator = float(expected_units * (expected_units - 1))
    score = numerator / denominator
    return float(score.clamp(-1.0, 1.0).cpu().item())


def summarize_feature_scores(scores: Mapping[int, float | None]) -> dict[str, Any]:
    """Summarize eligible feature scores without imputing missing evidence."""
    total = len(scores)
    eligible_values = [float(value) for value in scores.values() if value is not None]
    if not eligible_values:
        return {
            "feature_count": total,
            "eligible_feature_count": 0,
            "eligibility_coverage": 0.0 if total else None,
            "macro_mean": None,
            "median": None,
            "q1": None,
            "q3": None,
        }
    values = torch.tensor(eligible_values, dtype=torch.float32)
    return {
        "feature_count": total,
        "eligible_feature_count": len(eligible_values),
        "eligibility_coverage": len(eligible_values) / total,
        "macro_mean": float(values.mean().item()),
        "median": float(values.median().item()),
        "q1": float(torch.quantile(values, 0.25).item()),
        "q3": float(torch.quantile(values, 0.75).item()),
    }


def crop_rule_metadata(*, token_grid: tuple[int, int], crop_scale: float) -> dict[str, Any]:
    """Return the exact crop geometry contract used by ``crop_token_patch``."""
    if token_grid[0] <= 0 or token_grid[1] <= 0 or crop_scale <= 0:
        raise ValueError("token_grid dimensions and crop_scale must be positive")
    return {
        "record_schema": "semantic-crop-rule.v1",
        "token_order": "row_major",
        "center": "center_of_selected_visual_token_cell",
        "square_edge_pixels": "crop_scale * max(image_width/grid_width, image_height/grid_height)",
        "crop_scale_in_token_cells": float(crop_scale),
        "integer_rounding": "python_round_then_int",
        "boundary_policy": "clip_to_image_without_padding",
        "color_mode": "RGB",
        "token_grid": [int(token_grid[0]), int(token_grid[1])],
    }


class _ImageCache:
    def __init__(self, root: Path, *, max_items: int = 128) -> None:
        self.root = root
        self.max_items = max_items
        self.images: OrderedDict[Path, Image.Image] = OrderedDict()

    def get(self, value: str) -> Image.Image:
        path = Path(value)
        resolved = path if path.is_absolute() else self.root / path
        cached = self.images.get(resolved)
        if cached is not None:
            self.images.move_to_end(resolved)
            return cached
        if not resolved.is_file():
            raise FileNotFoundError(f"semantic evidence image does not exist: {resolved}")
        image = Image.open(resolved).convert("RGB")
        self.images[resolved] = image
        if len(self.images) > self.max_items:
            _, evicted = self.images.popitem(last=False)
            evicted.close()
        return image

    def close(self) -> None:
        while self.images:
            _, image = self.images.popitem(last=False)
            image.close()


def evaluate_semantic_coherence(
    manifest_rows: Sequence[Mapping[str, Any]],
    *,
    artifact_root: str | Path,
    token_grid: tuple[int, int],
    crop_scale: float,
    encoders: Mapping[str, VisualEncoder],
    top_units: int = 64,
    feature_count: int | None = None,
    feature_indices: Sequence[int] | None = None,
    image_cache_size: int = 128,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Evaluate top-unique-image crops with one or more frozen visual encoders."""
    if not encoders:
        raise ValueError("at least one visual encoder is required")
    evidence = select_unique_image_evidence(
        manifest_rows,
        top_units=top_units,
        feature_count=feature_count,
        feature_indices=feature_indices,
    )
    score_maps: dict[str, dict[int, float | None]] = {
        name: {item.feature_index: None for item in evidence} for name in encoders
    }
    output_rows: list[dict[str, Any]] = []
    image_cache = _ImageCache(Path(artifact_root), max_items=image_cache_size)
    try:
        for item in evidence:
            output_row: dict[str, Any] = {
                "record_schema": "semantic-coherence-feature.v1",
                "feature_index": item.feature_index,
                "required_unique_images": top_units,
                "unique_image_count": item.unique_image_count,
                "eligible": item.eligible,
                "scores": {},
            }
            if item.eligible:
                crops: list[Image.Image] = []
                for row in item.rows:
                    image_path = row.get("image_path")
                    if not isinstance(image_path, str) or not image_path:
                        raise KeyError("eligible semantic evidence rows require image_path")
                    token_index = int(row["token_index"])
                    crop = crop_token_patch(
                        image_cache.get(image_path),
                        token_index,
                        grid_shape=token_grid,
                        crop_scale=crop_scale,
                    ).convert("RGB")
                    crops.append(crop)
                try:
                    for name, encoder in encoders.items():
                        embeddings = encoder.encode_images(crops)
                        score = mean_pairwise_cosine(embeddings, expected_units=top_units)
                        score_maps[name][item.feature_index] = score
                        output_row["scores"][name] = score
                finally:
                    for crop in crops:
                        crop.close()
            output_rows.append(output_row)
    finally:
        image_cache.close()

    summary = {
        "record_schema": "semantic-coherence-summary.v1",
        "required_unique_images": top_units,
        "crop_rule": crop_rule_metadata(token_grid=token_grid, crop_scale=crop_scale),
        "encoders": {
            name: {
                "config": encoder.config.as_dict(),
                "score_summary": summarize_feature_scores(score_maps[name]),
            }
            for name, encoder in encoders.items()
        },
    }
    return output_rows, summary


def build_visual_encoder(config: VisualEncoderConfig) -> VisualEncoder:
    """Build a frozen visual encoder from its immutable specification."""
    return TransformersVisualEncoder(config)
