"""Dictionary-quality report quantities for trained SAE collections.

Streaming reconstruction moments (model-space and raw-space MSE and explained
variance), dictionary utilization (evaluation-inactive features, mean L0, TopK
fill rate), checkpoint dead-feature statistics, the deterministic feature sample
used for semantic coherence, and the per-image maxima and top unique-image
evidence that feed ``dscope.evaluate.coherence``.

``UnitRuntime``, ``evaluate_unit_batch``, ``unit_metrics`` and
``semantic_unit_summaries`` are the per-unit steps of ``dscope evaluate
dictionary`` (``dscope.evaluate.post_training``); ``run_semantic_coherence`` is
``dscope evaluate coherence``.
"""

from __future__ import annotations

import hashlib
import heapq
import json
import random
from contextlib import nullcontext
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from dscope.config import load_config
from dscope.evaluate.coherence import (
    VisualEncoderConfig,
    build_visual_encoder,
    evaluate_semantic_coherence,
    summarize_feature_scores,
)
from dscope.hub.digest import sha256_file
from dscope.runtime import git_commit
from dscope.sae.checkpoint import CheckpointBundle
from dscope.sae.normalize import ActivationNormalizer, uses_raw_activation_space
from dscope.train.config import SAEUnitSpec
from dscope.train.io import write_json, write_jsonl
from dscope.train.streams.double_buffer import flatten_activation

__all__ = [
    "ReconstructionMoments",
    "TopEvidenceTracker",
    "UnitRuntime",
    "checkpoint_dead_feature_metrics",
    "deterministic_feature_sample",
    "evaluate_unit_batch",
    "model_space_input",
    "move_normalizer",
    "raw_space_reconstruction",
    "read_jsonl",
    "run_semantic_coherence",
    "sampled_dense_image_maxima",
    "sampled_image_maxima",
    "semantic_unit_summaries",
    "unit_metrics",
]


@dataclass
class ReconstructionMoments:
    """Mergeable target and residual moments for reconstruction metrics."""

    total_values: int = 0
    target_sum: Tensor | None = None
    target_sum_squares: Tensor | None = None
    residual_sum: Tensor | None = None
    residual_sum_squares: Tensor | None = None

    def update(self, target: Tensor, reconstruction: Tensor) -> None:
        """Accumulate one reconstruction batch."""
        if target.shape != reconstruction.shape:
            raise ValueError("target and reconstruction shapes must match")
        if target.numel() == 0:
            return
        target_float = target.float()
        residual = target_float - reconstruction.float()
        self.total_values += residual.numel()
        values = (
            target_float.sum().detach(),
            target_float.square().sum().detach(),
            residual.sum().detach(),
            residual.square().sum().detach(),
        )
        names = ("target_sum", "target_sum_squares", "residual_sum", "residual_sum_squares")
        for name, value in zip(names, values, strict=True):
            previous = getattr(self, name)
            setattr(self, name, value if previous is None else previous + value)

    def metrics(self) -> dict[str, float]:
        """Return aggregate MSE and explained variance."""
        if self.total_values <= 0:
            raise RuntimeError("reconstruction evaluation produced no values")
        if (
            self.target_sum is None
            or self.target_sum_squares is None
            or self.residual_sum is None
            or self.residual_sum_squares is None
        ):
            raise RuntimeError("reconstruction moments are incomplete")
        target_sum = float(self.target_sum.detach().cpu().item())
        target_sum_squares = float(self.target_sum_squares.detach().cpu().item())
        residual_sum = float(self.residual_sum.detach().cpu().item())
        residual_sum_squares = float(self.residual_sum_squares.detach().cpu().item())
        mse = residual_sum_squares / self.total_values
        target_mean = target_sum / self.total_values
        residual_mean = residual_sum / self.total_values
        target_variance = max(target_sum_squares / self.total_values - target_mean**2, 1e-12)
        residual_variance = residual_sum_squares / self.total_values - residual_mean**2
        return {
            "mse": mse,
            "explained_variance": 1.0 - residual_variance / target_variance,
        }


def model_space_input(normalizer: ActivationNormalizer, raw_activations: Tensor) -> Tensor:
    """Return the activation space reconstructed by the trained SAE."""
    raw = raw_activations.float()
    if uses_raw_activation_space(normalizer.config.type):
        return raw
    return normalizer.transform(raw)


def raw_space_reconstruction(normalizer: ActivationNormalizer, model_reconstruction: Tensor) -> Tensor | None:
    """Invert a model-space reconstruction when the configured transform permits it."""
    if uses_raw_activation_space(normalizer.config.type):
        return model_reconstruction.float()
    if normalizer.config.type == "layernorm_sqrt_d":
        return None
    return normalizer.inverse(model_reconstruction.float())


def deterministic_feature_sample(
    unit_id: str,
    *,
    feature_count: int,
    sample_count: int,
    seed: int,
) -> tuple[int, ...]:
    """Sample stable feature IDs, shared across models with the same unit ID."""
    if not unit_id.strip():
        raise ValueError("unit_id must not be empty")
    if feature_count <= 0 or not 0 < sample_count <= feature_count:
        raise ValueError("sample_count must be in [1, feature_count]")
    digest = hashlib.sha256(f"{seed}:{unit_id}".encode()).digest()
    unit_seed = int.from_bytes(digest[:8], byteorder="big", signed=False)
    return tuple(sorted(random.Random(unit_seed).sample(range(feature_count), sample_count)))


def sampled_image_maxima(
    active_feature_indices: Tensor,
    active_values: Tensor,
    sampled_features: Tensor,
    *,
    image_count: int,
    feature_count: int | None = None,
) -> list[tuple[int, int, int, float]]:
    """Return each sampled feature's maximum positive activation per image.

    The returned tuples contain ``(feature_id, image_offset, token_index, value)``.
    Ties use the lowest token index for deterministic evidence.
    """
    if active_feature_indices.shape != active_values.shape or active_feature_indices.ndim != 2:
        raise ValueError("active indices and values must be matching [tokens, top_k] tensors")
    if image_count <= 0 or active_feature_indices.shape[0] % image_count:
        raise ValueError("token rows must divide evenly across images")
    if sampled_features.ndim != 1 or sampled_features.numel() == 0:
        raise ValueError("sampled_features must be a non-empty vector")
    if torch.unique(sampled_features).numel() != sampled_features.numel():
        raise ValueError("sampled_features must be unique")

    device = active_feature_indices.device
    sampled = sampled_features.to(device=device, dtype=torch.long)
    if feature_count is None:
        feature_count = int(max(active_feature_indices.max().item(), sampled.max().item())) + 1
    if feature_count <= 0:
        raise ValueError("feature_count must be positive")
    lookup = torch.full((feature_count,), -1, dtype=torch.long, device=device)
    lookup[sampled] = torch.arange(sampled.numel(), device=device)
    local_indices = lookup[active_feature_indices.long()]
    values = active_values.float()
    valid = (local_indices >= 0) & (values > 0) & torch.isfinite(values)
    token_rows = active_feature_indices.shape[0]
    tokens_per_image = token_rows // image_count
    row_indices = torch.arange(token_rows, device=device).unsqueeze(1).expand_as(active_feature_indices)
    image_indices = row_indices // tokens_per_image
    token_indices = row_indices % tokens_per_image
    groups = local_indices * image_count + image_indices

    valid_groups = groups[valid]
    valid_values = values[valid]
    group_count = sampled.numel() * image_count
    maxima = torch.full((group_count,), -torch.inf, dtype=torch.float32, device=device)
    maxima.scatter_reduce_(0, valid_groups, valid_values, reduce="amax", include_self=True)

    is_maximum = valid & (values == maxima[groups.clamp_min(0)])
    maximum_groups = groups[is_maximum]
    maximum_tokens = token_indices[is_maximum]
    selected_tokens = torch.full((group_count,), tokens_per_image, dtype=torch.long, device=device)
    selected_tokens.scatter_reduce_(0, maximum_groups, maximum_tokens, reduce="amin", include_self=True)

    present = torch.isfinite(maxima)
    present_groups = present.nonzero(as_tuple=False).flatten()
    local_feature_ids = present_groups // image_count
    image_offsets = present_groups % image_count
    feature_ids = sampled[local_feature_ids]
    return list(
        zip(
            feature_ids.detach().cpu().tolist(),
            image_offsets.detach().cpu().tolist(),
            selected_tokens[present].detach().cpu().tolist(),
            maxima[present].detach().cpu().tolist(),
            strict=True,
        )
    )


def sampled_dense_image_maxima(
    acts: Tensor,
    sampled_features: Tensor,
    *,
    image_count: int,
) -> list[tuple[int, int, int, float]]:
    """Return image-level maxima for sampled features from dense SAE activations."""
    if acts.ndim != 2:
        raise ValueError("acts must be shaped [tokens, features]")
    if image_count <= 0 or acts.shape[0] % image_count:
        raise ValueError("token rows must divide evenly across images")
    if sampled_features.ndim != 1 or sampled_features.numel() == 0:
        raise ValueError("sampled_features must be a non-empty vector")
    sampled = sampled_features.to(device=acts.device, dtype=torch.long)
    if int(sampled.min().item()) < 0 or int(sampled.max().item()) >= acts.shape[1]:
        raise ValueError("sampled feature index is out of range")
    tokens_per_image = acts.shape[0] // image_count
    values = acts[:, sampled].float().reshape(image_count, tokens_per_image, sampled.numel())
    maxima, token_indices = values.max(dim=1)
    rows: list[tuple[int, int, int, float]] = []
    for image_index in range(image_count):
        positive = (maxima[image_index] > 0).nonzero(as_tuple=False).flatten()
        for local_feature_index in positive.detach().cpu().tolist():
            rows.append(
                (
                    int(sampled[local_feature_index].item()),
                    image_index,
                    int(token_indices[image_index, local_feature_index].item()),
                    float(maxima[image_index, local_feature_index].item()),
                )
            )
    return rows


@dataclass
class TopEvidenceTracker:
    """Retain top positive unique-image evidence for sampled features."""

    feature_indices: tuple[int, ...]
    top_units: int
    _heaps: dict[int, list[tuple[float, int, int, dict[str, Any]]]] = field(init=False)

    def __post_init__(self) -> None:
        if self.top_units <= 1:
            raise ValueError("top_units must be greater than one")
        if not self.feature_indices or len(set(self.feature_indices)) != len(self.feature_indices):
            raise ValueError("feature_indices must be non-empty and unique")
        self._heaps = {feature_index: [] for feature_index in self.feature_indices}

    def consider(
        self,
        *,
        feature_index: int,
        activation: float,
        sample_index: int,
        token_index: int,
        record: dict[str, Any],
    ) -> None:
        """Consider one image-level feature maximum."""
        if feature_index not in self._heaps or activation <= 0:
            return
        item = (float(activation), -int(sample_index), -int(token_index), dict(record))
        heap = self._heaps[feature_index]
        if len(heap) < self.top_units:
            heapq.heappush(heap, item)
        elif item[:3] > heap[0][:3]:
            heapq.heapreplace(heap, item)

    def rows(self, *, unit_id: str, global_offset: int) -> list[dict[str, Any]]:
        """Return deterministic descending evidence rows for scoring."""
        rows: list[dict[str, Any]] = []
        for feature_index in self.feature_indices:
            ordered = sorted(self._heaps[feature_index], key=lambda item: (-item[0], -item[1], -item[2]))
            for activation, _, _, raw in ordered:
                rows.append(
                    {
                        **raw,
                        "unit_id": unit_id,
                        "local_feature_index": feature_index,
                        "feature_index": global_offset + feature_index,
                        "activation": activation,
                    }
                )
        return rows

    def eligible_feature_count(self) -> int:
        """Return sampled features with the required unique-image evidence."""
        return sum(len(heap) == self.top_units for heap in self._heaps.values())


def checkpoint_dead_feature_metrics(trainer_state: dict[str, Any]) -> dict[str, int | float]:
    """Recover the checkpoint's inactivity-window dead-feature statistics."""
    tracker = trainer_state.get("dead_tracker")
    if not isinstance(tracker, dict):
        raise ValueError("checkpoint trainer state is missing dead_tracker")
    last_active = tracker.get("last_active_at")
    if not isinstance(last_active, Tensor):
        raise TypeError("dead_tracker.last_active_at must be a tensor")
    tokens_seen = int(tracker["tokens_seen"])
    examples_until_dead = int(tracker["examples_until_dead"])
    dead = (tokens_seen - last_active.long()) >= examples_until_dead
    dead_count = int(dead.sum().item())
    return {
        "training_tokens_seen": tokens_seen,
        "training_dead_feature_count": dead_count,
        "training_dead_feature_ratio": dead_count / last_active.numel(),
    }


# ---------------------------------------------------------------------------
# Per-unit steps of the shared post-training evaluation.
# ---------------------------------------------------------------------------


@dataclass
class UnitRuntime:
    """Loaded checkpoint and streaming evaluation state for one SAE unit."""

    ordinal: int
    spec: SAEUnitSpec
    bundle: CheckpointBundle
    checkpoint_path: Path
    checkpoint_sha256: str
    hook_name: str
    sampled_features: tuple[int, ...]
    positive_counts: Tensor
    model_moments: ReconstructionMoments = field(default_factory=ReconstructionMoments)
    raw_moments: ReconstructionMoments | None = field(default_factory=ReconstructionMoments)
    evidence: TopEvidenceTracker | None = None


def move_normalizer(bundle: CheckpointBundle, device: torch.device) -> None:
    """Move a checkpoint normalizer's fitted tensors to ``device`` in place."""
    for name in ("mean", "scale", "raw_mean", "raw_std"):
        value = getattr(bundle.normalizer, name)
        if isinstance(value, Tensor):
            setattr(bundle.normalizer, name, value.to(device))


def _autocast(device: torch.device, compute_dtype: str) -> Any:
    if device.type == "cuda" and compute_dtype == "bf16":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


@torch.inference_mode()
def evaluate_unit_batch(
    runtime: UnitRuntime,
    raw_activations: Tensor,
    *,
    image_count: int,
    sample_start: int,
    image_rows: list[dict[str, Any]],
    compute_dtype: str,
    sae_batch_size_tokens: int,
) -> None:
    """Accumulate one generated-image batch into a unit's moments, utilization counts and evidence."""
    flattened = flatten_activation(raw_activations)
    if flattened.shape[0] % image_count:
        raise ValueError("captured tokens must divide evenly across generated images")
    tokens_per_image = flattened.shape[0] // image_count
    if sae_batch_size_tokens < tokens_per_image or sae_batch_size_tokens % tokens_per_image:
        raise ValueError("sae_batch_size_tokens must contain an integer number of images")
    images_per_chunk = sae_batch_size_tokens // tokens_per_image
    sampled = torch.tensor(runtime.sampled_features, dtype=torch.long, device=flattened.device)
    assert runtime.evidence is not None

    for image_start in range(0, image_count, images_per_chunk):
        current_images = min(images_per_chunk, image_count - image_start)
        token_start = image_start * tokens_per_image
        token_end = token_start + current_images * tokens_per_image
        raw = flattened[token_start:token_end].float()
        model_input = model_space_input(runtime.bundle.normalizer, raw)
        with _autocast(model_input.device, compute_dtype):
            output = runtime.bundle.sae(model_input)
        runtime.model_moments.update(model_input, output.x_hat)
        reconstructed_raw = raw_space_reconstruction(runtime.bundle.normalizer, output.x_hat)
        if runtime.raw_moments is not None:
            if reconstructed_raw is None:
                raise RuntimeError("raw reconstruction availability changed within one unit")
            runtime.raw_moments.update(raw, reconstructed_raw)

        counts = (output.acts > 0).sum(dim=0, dtype=torch.long)
        runtime.positive_counts.add_(counts)

        maxima = sampled_dense_image_maxima(
            output.acts,
            sampled,
            image_count=current_images,
        )
        for feature_index, image_offset, token_index, activation in maxima:
            batch_image_offset = image_start + image_offset
            image_row = image_rows[batch_image_offset]
            runtime.evidence.consider(
                feature_index=feature_index,
                activation=activation,
                sample_index=sample_start + batch_image_offset,
                token_index=token_index,
                record={
                    **image_row,
                    "token_index": token_index,
                },
            )


def unit_metrics(runtime: UnitRuntime) -> dict[str, Any]:
    """Return one unit's ``sae-post-training-unit.v1`` report row (before semantic coherence)."""
    model_metrics = runtime.model_moments.metrics()
    raw_metrics = None if runtime.raw_moments is None else runtime.raw_moments.metrics()
    inactive_count = int((runtime.positive_counts == 0).sum().item())
    feature_count = runtime.bundle.sae.config.n_features
    top_k = getattr(runtime.bundle.sae.config, "top_k", None)
    positive_assignments = int(runtime.positive_counts.sum().item())
    evaluation_tokens = runtime.model_moments.total_values // runtime.bundle.sae.config.input_dim
    checkpoint_dead = checkpoint_dead_feature_metrics(runtime.bundle.trainer_state)
    selection = runtime.bundle.metadata.get("selection", {})
    assert runtime.evidence is not None
    return {
        "record_schema": "sae-post-training-unit.v1",
        "unit_id": runtime.spec.id,
        "activation_layer": runtime.spec.activation.layer,
        "activation_hook": runtime.spec.activation.hook,
        "hook_name": runtime.hook_name,
        "normalization_type": runtime.bundle.normalizer.config.type,
        "normalization_center": runtime.bundle.normalizer.config.center,
        "sae_type": runtime.bundle.metadata.get("sae_type", runtime.spec.sae.get("type", "topk")),
        "checkpoint_path": str(runtime.checkpoint_path),
        "checkpoint_sha256": runtime.checkpoint_sha256,
        "checkpoint_best_step": selection.get("best_step"),
        "checkpoint_validation_mse": selection.get("best_validation_mse"),
        "checkpoint_validation_explained_variance": selection.get("best_validation_explained_variance"),
        "feature_count": feature_count,
        "top_k": top_k,
        "evaluation_tokens": evaluation_tokens,
        "model_space_mse": model_metrics["mse"],
        "model_space_explained_variance": model_metrics["explained_variance"],
        "raw_space_available": raw_metrics is not None,
        "raw_space_mse": None if raw_metrics is None else raw_metrics["mse"],
        "raw_space_explained_variance": None if raw_metrics is None else raw_metrics["explained_variance"],
        **checkpoint_dead,
        "evaluation_positive_inactive_feature_count": inactive_count,
        "evaluation_positive_inactive_feature_ratio": inactive_count / feature_count,
        "evaluation_positive_assignments": positive_assignments,
        "evaluation_mean_l0": positive_assignments / max(evaluation_tokens, 1),
        "evaluation_positive_topk_fill_rate": (
            None if top_k is None else positive_assignments / max(evaluation_tokens * top_k, 1)
        ),
        "semantic_sample_count": len(runtime.sampled_features),
        "semantic_sample_feature_ids": list(runtime.sampled_features),
        "semantic_evidence_eligible_count": runtime.evidence.eligible_feature_count(),
    }


def semantic_unit_summaries(
    score_rows: list[dict[str, Any]],
    runtimes: list[UnitRuntime],
    *,
    encoder_names: list[str],
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Map globally indexed coherence rows back to units and summarize each unit's scores."""
    mapping: dict[int, tuple[str, int]] = {}
    for runtime in runtimes:
        offset = runtime.ordinal * runtime.bundle.sae.config.n_features
        for feature_index in runtime.sampled_features:
            mapping[offset + feature_index] = (runtime.spec.id, feature_index)

    rewritten: list[dict[str, Any]] = []
    per_unit_scores: dict[str, dict[str, dict[int, float | None]]] = {
        runtime.spec.id: {
            name: {feature_index: None for feature_index in runtime.sampled_features} for name in encoder_names
        }
        for runtime in runtimes
    }
    for row in score_rows:
        global_index = int(row["feature_index"])
        unit_id, local_index = mapping[global_index]
        rewritten_row = {
            **row,
            "unit_id": unit_id,
            "global_feature_index": global_index,
            "feature_index": local_index,
        }
        rewritten.append(rewritten_row)
        for name in encoder_names:
            value = row.get("scores", {}).get(name)
            per_unit_scores[unit_id][name][local_index] = None if value is None else float(value)

    summaries = {
        unit_id: {name: summarize_feature_scores(scores) for name, scores in encoder_scores.items()}
        for unit_id, encoder_scores in per_unit_scores.items()
    }
    return rewritten, summaries


# ---------------------------------------------------------------------------
# Report files.
# ---------------------------------------------------------------------------


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a non-empty semantic-evidence manifest of JSON objects."""
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise TypeError(f"manifest row {line_number} must be an object")
            rows.append(row)
    if not rows:
        raise ValueError(f"semantic evidence manifest is empty: {path}")
    return rows


# ---------------------------------------------------------------------------
# ``dscope evaluate coherence``: score an existing unique-image evidence manifest.
# ---------------------------------------------------------------------------


def _validated_code_revision(semantic: dict[str, Any]) -> str:
    """Return the code revision and enforce any revision pinned by the config.

    The pin is read from ``source_revisions.sae_diffusion``, the key name the
    legacy configs used; it is compared with this repository's revision.
    """
    actual = git_commit(Path(__file__).resolve().parents[3])
    revisions = semantic.get("source_revisions", {})
    if not isinstance(revisions, dict):
        raise TypeError("semantic_coherence.source_revisions must be a mapping")
    expected = revisions.get("sae_diffusion")
    if expected is not None and str(expected) != actual:
        raise RuntimeError(f"code revision mismatch: expected {expected}, running {actual}")
    return actual


def run_semantic_coherence(
    config_path: str | Path,
    *,
    manifest_path: str | Path,
    artifact_root: str | Path,
    output_dir: str | Path,
) -> dict[str, Any]:
    """Run the immutable two-encoder semantic-coherence protocol.

    Writes ``feature_scores.jsonl`` and ``summary.json`` to ``output_dir`` and
    returns the summary.
    """
    config_path = Path(config_path)
    manifest_path = Path(manifest_path)
    output_dir = Path(output_dir)
    config = load_config(config_path)
    semantic = config.get("semantic_coherence", config)
    code_revision = _validated_code_revision(semantic)
    crop = semantic["crop"]
    token_grid = tuple(int(value) for value in crop["token_grid"])
    if len(token_grid) != 2:
        raise ValueError("semantic_coherence.crop.token_grid must have two dimensions")
    encoder_configs = [VisualEncoderConfig.from_mapping(value) for value in semantic["encoders"]]
    if len({value.name for value in encoder_configs}) != len(encoder_configs):
        raise ValueError("semantic coherence encoder names must be unique")
    encoders = {value.name: build_visual_encoder(value) for value in encoder_configs}
    rows, summary = evaluate_semantic_coherence(
        read_jsonl(manifest_path),
        artifact_root=artifact_root,
        token_grid=(token_grid[0], token_grid[1]),
        crop_scale=float(crop["scale_in_token_cells"]),
        encoders=encoders,
        top_units=int(semantic.get("top_units", 64)),
        feature_count=(None if semantic.get("feature_count") is None else int(semantic["feature_count"])),
        image_cache_size=int(semantic.get("image_cache_size", 128)),
    )
    summary.update(
        {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "code_revision": code_revision,
            "config_file": config_path.name,
            "config_sha256": sha256_file(config_path),
            "source_manifest_file": manifest_path.name,
            "source_manifest_sha256": sha256_file(manifest_path),
        }
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(output_dir / "feature_scores.jsonl", rows)
    write_json(output_dir / "summary.json", summary)
    return summary
