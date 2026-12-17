"""Train multiple SAE units from one shared visual-DiT activation pipeline.

``run_multi_training`` is the logic behind ``dscope train multi``: one model
forward feeds every unit in ``sae_units``, each unit keeps its own trainer,
normalizer and ``latest.pt``/``best.pt`` checkpoints under ``units/<id>/``, and
``best.pt`` is selected by held-out validation MSE.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import torch
from torch import Tensor

from dscope.config import save_config
from dscope.hub.digest import sha256_file
from dscope.models import VisualModelAdapter, get_visual_adapter
from dscope.runtime import git_commit
from dscope.sae.normalize import ActivationNormalizer, NormalizerConfig
from dscope.train.config import MultiSAEPlan, SAEUnitSpec, resolve_multi_sae_plan
from dscope.train.logging import init_wandb, require_wandb
from dscope.train.producer import MultiPromptActivationProducer
from dscope.train.streams import MultiLayerActivationStream, MultiLayerProducerBatch
from dscope.train.trainer import PendingSAEUpdate, SAETrainer, SAETrainerConfig, ValidationMoments

_WANDB_UNIT_TRAIN_METRICS = (
    "loss",
    "train_mse",
    "explained_variance",
    "auxk_loss",
    "sparsity_loss",
    "mean_l0",
    "sparsity_coefficient",
    "effective_sparsity_coefficient",
    "dead_feature_count",
    "dead_feature_ratio",
    "activation_bias_norm",
    "sae_update_time",
    "sae_tokens_per_second",
)
_WANDB_PIPELINE_METRICS = (
    "shared_step_seconds",
    "amortized_step_seconds_per_sae",
    "aggregate_layer_tokens_per_second",
    "refill_seconds",
    "buffer_backlog_bytes",
    "buffer_max_backlog_bytes",
    "device_memory_allocated_bytes",
    "device_memory_reserved_bytes",
    "device_peak_memory_allocated_bytes",
    "device_peak_memory_reserved_bytes",
)


def _wandb_key(prefix: str, key: str) -> str:
    normalized = prefix.strip("/")
    return f"{normalized}/{key}" if normalized else key


@dataclass
class BestCheckpointState:
    """Best checkpoint selected only by held-out reconstruction MSE."""

    best_mse: float | None = None
    step: int | None = None
    validation_mse: float | None = None
    validation_explained_variance: float | None = None
    dead_feature_ratio: float | None = None
    mean_l0: float | None = None

    def consider(self, metrics: dict[str, Any]) -> bool:
        """Update when held-out validation MSE improves."""
        mse = float(metrics["validation_mse"])
        dead_ratio = float(metrics["validation_dead_feature_ratio"])
        if self.best_mse is not None and mse >= self.best_mse:
            return False
        self.best_mse = mse
        self.step = int(metrics["step"])
        self.validation_mse = mse
        self.validation_explained_variance = float(metrics["validation_explained_variance"])
        self.dead_feature_ratio = dead_ratio
        self.mean_l0 = float(metrics.get("validation_mean_l0", float("nan")))
        return True

    def as_dict(self) -> dict[str, Any]:
        """Return JSON-serializable selection state."""
        return {
            "best_step": self.step,
            "best_validation_mse": self.validation_mse,
            "best_validation_explained_variance": self.validation_explained_variance,
            "best_dead_feature_ratio": self.dead_feature_ratio,
            "best_validation_mean_l0": self.mean_l0,
            "selection_policy": "min_validation_mse",
        }


class FixedUnitStream:
    """Expose one aligned unit tensor through the standard trainer API."""

    def __init__(self, x: Tensor, metadata: dict[str, Any]) -> None:
        self.x = x
        self.metadata = metadata

    def next_batch(self, batch_size_tokens: int) -> dict[str, Any]:
        if self.x.shape[0] != batch_size_tokens:
            raise ValueError(f"fixed unit batch has {self.x.shape[0]} tokens, requested {batch_size_tokens}")
        return {"x": self.x, "metadata": self.metadata}


def build_unit_trainer_config(unit: SAEUnitSpec, *, input_dim: int, device: str) -> SAETrainerConfig:
    """Build a standard SAE trainer from one resolved unit."""
    return SAETrainerConfig(
        input_dim=input_dim,
        sae_type=unit.sae["type"],
        expansion_factor=int(unit.sae["expansion_factor"]),
        top_k=int(unit.sae["top_k"]),
        auxk_coef=float(unit.sae["auxk_coef"]),
        sparsity_coefficient=float(unit.sae["sparsity_coefficient"]),
        sparsity_warmup_steps=int(unit.training["sparsity_warmup_steps"]),
        jumprelu_initial_threshold=float(unit.sae["jumprelu_initial_threshold"]),
        jumprelu_bandwidth=float(unit.sae["jumprelu_bandwidth"]),
        jumprelu_initial_l0=unit.sae["jumprelu_initial_l0"],
        jumprelu_threshold_calibration_tokens=int(unit.sae["jumprelu_threshold_calibration_tokens"]),
        examples_until_dead=int(unit.sae["examples_until_dead"]),
        lr=float(unit.training["lr"]),
        decoder_unit_norm=bool(unit.sae["decoder_unit_norm"]),
        normalization_type=unit.normalization["type"],
        normalization_center=unit.normalization["center"],
        geometric_median_max_iter=int(unit.normalization["geometric_median_max_iter"]),
        geometric_median_tol=float(unit.normalization["geometric_median_tol"]),
        compute_dtype=unit.training["compute_dtype"],
        optimizer_fused=bool(unit.training["optimizer_fused"]),
        device=device,
    )


def _normalization_group_id(unit: SAEUnitSpec, *, scope: str) -> str:
    """Return the fitted-normalizer identity under the selected ownership scope."""
    payload = {
        "activation": unit.activation.key,
        "normalization": unit.normalization,
    }
    if scope == "per_unit":
        payload["unit_id"] = unit.id
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:12]
    return f"{unit.activation.key}:{unit.normalization['type']}:{digest}"


def _fit_normalizers(
    plan: MultiSAEPlan,
    tensors: dict[str, Tensor],
    hook_names: dict[str, str],
) -> tuple[dict[str, ActivationNormalizer], dict[str, str]]:
    """Fit normalizers under either shared-pair or independent-unit ownership."""
    normalizers: dict[str, ActivationNormalizer] = {}
    unit_groups: dict[str, str] = {}
    for unit in plan.units:
        group_id = _normalization_group_id(unit, scope=plan.pipeline.normalization_scope)
        unit_groups[unit.id] = group_id
        if group_id in normalizers:
            continue
        config = NormalizerConfig(
            type=unit.normalization["type"],
            center=unit.normalization["center"],
            geometric_median_max_iter=int(unit.normalization["geometric_median_max_iter"]),
            geometric_median_tol=float(unit.normalization["geometric_median_tol"]),
        )
        normalizer = ActivationNormalizer(config)
        hook_name = hook_names[unit.activation.key]
        normalizer.fit(tensors[hook_name].float())
        normalizers[group_id] = normalizer
    return normalizers, unit_groups


def _synthetic_producer(
    config: dict[str, Any],
    *,
    activation_names: list[str],
    seed: int,
) -> Any:
    runtime = config.get("runtime", {})
    forward_batch = int(runtime.get("synthetic_forward_batch", 2))
    tokens = int(runtime.get("synthetic_tokens", 4))
    hidden_dim = int(runtime.get("synthetic_hidden_dim", 6))
    generator = torch.Generator().manual_seed(seed)

    def produce() -> MultiLayerProducerBatch:
        base = torch.randn(forward_batch, tokens, hidden_dim, generator=generator)
        return MultiLayerProducerBatch(
            x={name: base + index for index, name in enumerate(activation_names)},
            metadata={
                "prompt_count": forward_batch,
                "images_generated": forward_batch,
                "activation_tokens_generated": forward_batch * tokens,
                "producer_seconds": 0.0,
                "source": "synthetic",
            },
        )

    return produce


def _save_unit_checkpoint(
    trainer: SAETrainer,
    unit: SAEUnitSpec,
    *,
    path: Path,
    model_config: dict[str, Any],
    hook_name: str,
    checkpoint_role: str,
    normalization_state_id: str,
    normalization_scope: str,
    normalizer_state_sha256: str,
    selection: dict[str, Any] | None = None,
    include_optimizer: bool | None = None,
) -> None:
    metadata = {
        "unit_id": unit.id,
        "model_name": model_config.get("type"),
        "model_checkpoint": model_config.get("checkpoint"),
        "model_revision": model_config.get("revision"),
        "activation_source": "visual",
        "activation_layer": unit.activation.layer,
        "activation_hook": unit.activation.hook,
        "hook_name": hook_name,
        "input_transform": unit.normalization["type"],
        "input_center": unit.normalization["center"],
        "normalization_group_id": normalization_state_id,
        "normalization_scope": normalization_scope,
        "normalizer_state_sha256": normalizer_state_sha256,
        "sae_type": unit.sae["type"],
        "sparsity_coefficient": unit.sae["sparsity_coefficient"],
        "training_steps": unit.training["steps"],
        "sae_batch_size": unit.training["batch_size_tokens"],
        "checkpoint_role": checkpoint_role,
        "git_commit": git_commit(),
    }
    if selection is not None:
        metadata["selection"] = selection
    trainer.save(
        str(path),
        metadata=metadata,
        include_optimizer=(bool(unit.checkpoint["keep_optimizer"]) if include_optimizer is None else include_optimizer),
    )


def _unit_batch_metadata(
    shared_metadata: dict[str, Any],
    *,
    unit: SAEUnitSpec,
    hook_name: str,
) -> dict[str, Any]:
    metadata = dict(shared_metadata)
    metadata.update(
        {
            "unit_id": unit.id,
            "activation_layer": unit.activation.layer,
            "activation_hook": unit.activation.hook,
            "hook_name": hook_name,
            "chunk_metadata": shared_metadata.get("refill_metadata", []),
            "refill_chunk_metadata": shared_metadata.get("refill_metadata", []),
        }
    )
    return metadata


def _train_units_sequential(
    plan: MultiSAEPlan,
    trainers: dict[str, SAETrainer],
    tensors: dict[str, Tensor],
    shared_metadata: dict[str, Any],
    hook_names: dict[str, str],
) -> dict[str, dict[str, Any]]:
    unit_rows: dict[str, dict[str, Any]] = {}
    for unit in plan.units:
        hook_name = hook_names[unit.activation.key]
        metrics = trainers[unit.id].train_steps(
            FixedUnitStream(
                tensors[hook_name],
                _unit_batch_metadata(shared_metadata, unit=unit, hook_name=hook_name),
            ),
            steps=1,
            batch_size_tokens=plan.batch_size_tokens,
        )[0]
        trainers[unit.id].retain_latest_metric()
        unit_rows[unit.id] = metrics
    return unit_rows


def _train_units_parallel(
    plan: MultiSAEPlan,
    trainers: dict[str, SAETrainer],
    tensors: dict[str, Tensor],
    shared_metadata: dict[str, Any],
    hook_names: dict[str, str],
    cuda_streams: dict[str, torch.cuda.Stream],
    *,
    device: torch.device,
) -> dict[str, dict[str, Any]]:
    producer_stream = torch.cuda.current_stream(device)
    pending: dict[str, PendingSAEUpdate] = {}
    events: dict[str, tuple[torch.cuda.Event, torch.cuda.Event]] = {}
    for unit in plan.units:
        stream = cuda_streams[unit.id]
        stream.wait_stream(producer_stream)
        start = torch.cuda.Event(enable_timing=True)  # type: ignore[no-untyped-call]
        end = torch.cuda.Event(enable_timing=True)  # type: ignore[no-untyped-call]
        hook_name = hook_names[unit.activation.key]
        with torch.cuda.stream(stream):
            start.record(stream)
            pending[unit.id] = trainers[unit.id].enqueue_update(
                {
                    "x": tensors[hook_name],
                    "metadata": _unit_batch_metadata(shared_metadata, unit=unit, hook_name=hook_name),
                },
                batch_size_tokens=plan.batch_size_tokens,
            )
            end.record(stream)
        events[unit.id] = (start, end)
    torch.cuda.synchronize(device)
    unit_rows: dict[str, dict[str, Any]] = {}
    for unit in plan.units:
        start, end = events[unit.id]
        update_seconds = start.elapsed_time(end) / 1000.0
        unit_rows[unit.id] = trainers[unit.id].finalize_update(
            pending[unit.id],
            update_seconds=update_seconds,
            stream_seconds=0.0,
            step_seconds=update_seconds,
        )
        trainers[unit.id].retain_latest_metric()
    return unit_rows


def _load_shared_stream(
    config: dict[str, Any],
    plan: MultiSAEPlan,
) -> tuple[MultiLayerActivationStream, dict[str, str], VisualModelAdapter | None, float]:
    runtime = config.get("runtime", {})
    model_config = dict(config.get("model", {}))
    synthetic = bool(runtime.get("synthetic", False)) or model_config.get("type") == "synthetic"
    hook_names: dict[str, str] = {}
    model_load_seconds = 0.0
    adapter: VisualModelAdapter | None = None
    if synthetic:
        for request in plan.activation_requests:
            hook_names[request.key] = request.key
        producer = _synthetic_producer(
            config,
            activation_names=list(hook_names.values()),
            seed=plan.pipeline.seed,
        )
    else:
        model_config.setdefault("device", runtime.get("device", "cuda"))
        model_config.setdefault("load_vae", False)
        model_config.setdefault("progress_bar", False)
        started = time.perf_counter()
        adapter = get_visual_adapter(str(model_config["type"]))
        adapter.load(model_config)
        if adapter.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(adapter.device)
        model_load_seconds = time.perf_counter() - started
        hook_specs = []
        for request in plan.activation_requests:
            spec = adapter.resolve_visual_hook(request.layer, request.hook)
            hook_names[request.key] = spec.name
            hook_specs.append(spec)
        producer = MultiPromptActivationProducer(
            config,
            adapter=adapter,
            hook_specs=hook_specs,
            prompt_batch_size=plan.pipeline.prompt_batch_size,
            split="train",
            seed_offset=0,
            shuffle=plan.pipeline.shuffle,
        )
    stream = MultiLayerActivationStream(
        producer,
        activation_names=list(hook_names.values()),
        buffer_tokens=plan.pipeline.buffer_tokens,
        seed=plan.pipeline.seed,
        shuffle=plan.pipeline.shuffle,
        storage_dtype=plan.pipeline.storage_dtype,
        max_buffer_bytes=plan.pipeline.max_buffer_bytes,
    )
    return stream, hook_names, adapter, model_load_seconds


def _build_shared_validation_stream(
    config: dict[str, Any],
    plan: MultiSAEPlan,
    *,
    adapter: VisualModelAdapter | None,
    hook_names: dict[str, str],
) -> MultiLayerActivationStream:
    """Build a deterministic held-out stream that reuses every requested hook."""
    validation = plan.validation
    runtime = config.get("runtime", {})
    model_config = config.get("model", {})
    synthetic = bool(runtime.get("synthetic", False)) or model_config.get("type") == "synthetic"
    if synthetic:
        producer = _synthetic_producer(
            config,
            activation_names=list(hook_names.values()),
            seed=plan.pipeline.seed + 10_000,
        )
    else:
        if adapter is None:
            raise RuntimeError("real shared validation requires a loaded visual adapter")
        hook_specs = []
        for request in plan.activation_requests:
            spec = adapter.resolve_visual_hook(request.layer, request.hook)
            if hook_names[request.key] != spec.name:
                raise RuntimeError(f"validation hook changed for {request.key}: {spec.name}")
            hook_specs.append(spec)
        producer = MultiPromptActivationProducer(
            config,
            adapter=adapter,
            hook_specs=hook_specs,
            prompt_batch_size=validation.prompt_batch_size,
            split="validation",
            seed_offset=10_000,
            shuffle=False,
        )
    return MultiLayerActivationStream(
        producer,
        activation_names=list(hook_names.values()),
        buffer_tokens=validation.buffer_tokens,
        seed=plan.pipeline.seed + 10_000,
        shuffle=False,
        storage_dtype=validation.storage_dtype,
        max_buffer_bytes=validation.max_buffer_bytes,
    )


def _run_shared_validation(
    config: dict[str, Any],
    plan: MultiSAEPlan,
    trainers: dict[str, SAETrainer],
    hook_names: dict[str, str],
    *,
    adapter: VisualModelAdapter | None,
    step: int,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Generate one held-out multi-hook stream and evaluate every SAE on it."""
    stream = _build_shared_validation_stream(config, plan, adapter=adapter, hook_names=hook_names)
    accumulators = {unit.id: ValidationMoments() for unit in plan.units}
    unit_seconds = {unit.id: 0.0 for unit in plan.units}
    remaining = plan.validation.token_count
    refill_seconds = 0.0
    producer_calls = 0
    validation_prompt_ids: list[str] = []
    started = time.perf_counter()
    while remaining > 0:
        current_batch_size = min(plan.validation.batch_size_tokens, remaining)
        batch = stream.next_batch(current_batch_size)
        tensors = batch["x"]
        if not isinstance(tensors, dict):
            raise TypeError("multi-layer validation stream must return a tensor mapping")
        metadata = cast(dict[str, Any], batch.get("metadata", {}))
        refill_seconds += float(metadata.get("refill_seconds", 0.0))
        producer_calls += int(metadata.get("producer_calls", 0) or 0)
        refill_metadata = metadata.get("refill_metadata", [])
        if isinstance(refill_metadata, list):
            for chunk in refill_metadata:
                if isinstance(chunk, dict) and isinstance(chunk.get("prompt_ids"), list):
                    validation_prompt_ids.extend(str(prompt_id) for prompt_id in chunk["prompt_ids"])
        for unit in plan.units:
            unit_started = time.perf_counter()
            hook_name = hook_names[unit.activation.key]
            accumulators[unit.id].add(trainers[unit.id].validation_moments(tensors[hook_name]))
            unit_seconds[unit.id] += time.perf_counter() - unit_started
        remaining -= current_batch_size
    validation_seconds = time.perf_counter() - started
    unit_rows: dict[str, dict[str, Any]] = {}
    for unit in plan.units:
        row: dict[str, Any] = {
            "step": step,
            **accumulators[unit.id].metrics(input_dim=trainers[unit.id].config.input_dim),
        }
        dead = trainers[unit.id].dead_tracker.summary(include_activation_frequency=False)
        row.update(
            {
                "validation_dead_feature_count": dead.dead_count,
                "validation_dead_feature_ratio": dead.dead_ratio,
                "validation_unit_seconds": unit_seconds[unit.id],
            }
        )
        unit_rows[unit.id] = row
    pipeline_row = {
        "step": step,
        "validation_seconds": validation_seconds,
        "validation_refill_seconds": refill_seconds,
        "validation_producer_calls": producer_calls,
        "validation_prompt_count": len(validation_prompt_ids),
        "validation_prompt_ids_sha256": hashlib.sha256(
            json.dumps(validation_prompt_ids, separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
        "validation_tokens_per_unit": plan.validation.token_count,
        "validation_aggregate_layer_tokens": plan.validation.token_count * len(plan.units),
        "validation_aggregate_layer_tokens_per_second": (
            plan.validation.token_count * len(plan.units) / max(validation_seconds, 1e-12)
        ),
    }
    return unit_rows, pipeline_row


def _build_wandb_payload(
    *,
    step: int,
    pipeline_row: dict[str, Any],
    unit_rows: dict[str, dict[str, Any]],
    validation_rows: dict[str, dict[str, Any]] | None = None,
    selections: dict[str, BestCheckpointState] | None = None,
    validation_pipeline_row: dict[str, Any] | None = None,
    metric_prefix: str = "",
) -> dict[str, Any]:
    """Namespace one shared step for a single model-level W&B run."""
    payload: dict[str, Any] = {_wandb_key(metric_prefix, "trainer/step"): step}
    for key in _WANDB_PIPELINE_METRICS:
        if key in pipeline_row:
            payload[_wandb_key(metric_prefix, f"pipeline/{key}")] = pipeline_row[key]
    for unit_id, row in unit_rows.items():
        for key in _WANDB_UNIT_TRAIN_METRICS:
            if key in row:
                payload[_wandb_key(metric_prefix, f"units/{unit_id}/train/{key}")] = row[key]
    if validation_pipeline_row is not None:
        for key, value in validation_pipeline_row.items():
            if key != "step":
                payload[_wandb_key(metric_prefix, f"pipeline/validation/{key}")] = value
    if validation_rows is not None:
        for unit_id, row in validation_rows.items():
            prefix = _wandb_key(metric_prefix, f"units/{unit_id}/validation")
            payload[f"{prefix}/mse"] = row["validation_mse"]
            payload[f"{prefix}/explained_variance"] = row["validation_explained_variance"]
            payload[f"{prefix}/tokens"] = row["validation_tokens"]
            payload[f"{prefix}/mean_l0"] = row["validation_mean_l0"]
            payload[f"{prefix}/dead_feature_count"] = row["validation_dead_feature_count"]
            payload[f"{prefix}/dead_feature_ratio"] = row["validation_dead_feature_ratio"]
            if selections is not None:
                selection = selections[unit_id].as_dict()
                selection_prefix = _wandb_key(metric_prefix, f"units/{unit_id}/selection")
                payload[f"{selection_prefix}/best_step"] = selection["best_step"]
                payload[f"{selection_prefix}/best_validation_mse"] = selection["best_validation_mse"]
                payload[f"{selection_prefix}/best_dead_feature_ratio"] = selection["best_dead_feature_ratio"]
                payload[f"{selection_prefix}/best_validation_mean_l0"] = selection["best_validation_mean_l0"]
    return payload


def run_multi_training(config: dict[str, Any], *, output_dir: str | Path | None = None) -> dict[str, Any]:
    """Run one bounded shared-activation job and return its summary."""
    plan = resolve_multi_sae_plan(config)
    # A W&B block that cannot run fails here, before any output or model exists.
    require_wandb(config)
    runtime = config.get("runtime", {})
    run_dir = Path(output_dir or runtime.get("output_dir", "runs/multi_sae"))
    run_dir.mkdir(parents=True, exist_ok=True)
    units_root = run_dir / "units"
    units_root.mkdir(exist_ok=True)
    resolved_config = {
        key: value
        for key, value in config.items()
        if key not in {"activation_pipeline", "validation", "logging", "sae_unit_defaults", "sae_units"}
    }
    resolved_config.update(plan.as_dict())
    save_config(resolved_config, run_dir / "config.yaml")
    (run_dir / "git_commit.txt").write_text(git_commit(), encoding="utf-8")

    process_started = time.perf_counter()
    stream, hook_names, adapter, model_load_seconds = _load_shared_stream(config, plan)
    activation_pipeline_started = time.perf_counter()
    calibration_batch = stream.next_batch(plan.pipeline.normalization_calibration_tokens)
    calibration_tensors = calibration_batch["x"]
    if not isinstance(calibration_tensors, dict):
        raise TypeError("multi-layer stream must return a tensor mapping")
    fitted_normalizers, normalization_groups = _fit_normalizers(plan, calibration_tensors, hook_names)
    torch.save(
        {group_id: normalizer.state_dict() for group_id, normalizer in fitted_normalizers.items()},
        run_dir / "normalization_statistics.pt",
    )
    (run_dir / "normalization_statistics.json").write_text(
        json.dumps(
            {
                "calibration_tokens": plan.pipeline.normalization_calibration_tokens,
                "scope": plan.pipeline.normalization_scope,
                "groups": {
                    group_id: normalizer.input_statistics()
                    for group_id, normalizer in sorted(fitted_normalizers.items())
                },
                "unit_groups": normalization_groups,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    device = str(runtime.get("device", "cpu"))
    if plan.pipeline.unit_schedule == "parallel" and not device.startswith("cuda"):
        raise ValueError("parallel unit scheduling requires a CUDA or ROCm device")
    trainers: dict[str, SAETrainer] = {}
    metric_files: dict[str, Any] = {}
    checkpoint_paths: dict[str, dict[str, Path]] = {}
    normalizer_state_sha256: dict[str, str] = {}
    selections = {unit.id: BestCheckpointState() for unit in plan.units}
    latest_saved_steps = {unit.id: 0 for unit in plan.units}
    jumprelu_thresholds: dict[tuple[str, int, int], float] = {}
    for unit in plan.units:
        hook_name = hook_names[unit.activation.key]
        tensor = calibration_tensors[hook_name]
        torch.manual_seed(int(unit.training["seed"]))
        if device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(unit.training["seed"]))
        trainer = SAETrainer(
            build_unit_trainer_config(unit, input_dim=int(tensor.shape[1]), device=device),
            normalizer=fitted_normalizers[normalization_groups[unit.id]],
        )
        initial_l0 = unit.sae["jumprelu_initial_l0"]
        if unit.sae["type"] == "jumprelu" and initial_l0 is not None:
            threshold_key = (
                normalization_groups[unit.id],
                int(unit.training["seed"]),
                int(initial_l0),
            )
            shared_threshold = jumprelu_thresholds.get(threshold_key)
            trainer.initialize_sae_from_calibration(tensor, jumprelu_threshold=shared_threshold)
            if shared_threshold is None:
                calibrated = trainer.input_statistics.get("jumprelu_initial_threshold_mean")
                if calibrated is None:
                    raise RuntimeError("JumpReLU threshold calibration did not produce a threshold")
                jumprelu_thresholds[threshold_key] = float(calibrated)
        else:
            trainer.initialize_sae_from_calibration(tensor)
        trainers[unit.id] = trainer
        unit_dir = units_root / unit.id
        (unit_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
        save_config(unit.as_dict(), unit_dir / "config.yaml")
        normalizer_path = unit_dir / "normalizer_state.pt"
        torch.save(trainer.normalizer.state_dict(), normalizer_path)
        normalizer_state_sha256[unit.id] = sha256_file(normalizer_path)
        (unit_dir / "input_statistics.json").write_text(
            json.dumps(
                {
                    **trainer.input_statistics,
                    "normalization_scope": plan.pipeline.normalization_scope,
                    "normalizer_state_id": normalization_groups[unit.id],
                    "normalizer_state_sha256": normalizer_state_sha256[unit.id],
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        metric_files[unit.id] = (unit_dir / "metrics.jsonl").open("w", encoding="utf-8")
        checkpoint_paths[unit.id] = {
            "latest": unit_dir / "checkpoints" / "latest.pt",
            "best": unit_dir / "checkpoints" / "best.pt",
        }

    wandb_config = config.get("wandb", {})
    metric_prefix = str(wandb_config.get("metric_prefix", "")) if isinstance(wandb_config, dict) else ""
    wandb_shared_mode = isinstance(wandb_config, dict) and wandb_config.get("mode") == "shared"
    wandb_step_key = _wandb_key(metric_prefix, "trainer/step")
    wandb_run = init_wandb(config, run_dir=run_dir)
    wandb_run_id = getattr(wandb_run, "id", None)
    wandb_run_url = getattr(wandb_run, "url", None)
    wandb_run.define_metric(wandb_step_key)
    wandb_run.define_metric(_wandb_key(metric_prefix, "pipeline/*"), step_metric=wandb_step_key)
    wandb_run.define_metric(_wandb_key(metric_prefix, "units/*"), step_metric=wandb_step_key)
    wandb_run.log(
        {
            wandb_step_key: 0,
            _wandb_key(metric_prefix, "job/model_load_seconds"): model_load_seconds,
            _wandb_key(metric_prefix, "job/unit_count"): len(plan.units),
            _wandb_key(metric_prefix, "job/activation_request_count"): len(plan.activation_requests),
            _wandb_key(metric_prefix, "job/normalization_group_count"): len(fitted_normalizers),
            _wandb_key(metric_prefix, "job/normalization_scope"): plan.pipeline.normalization_scope,
            _wandb_key(metric_prefix, "job/normalization_calibration_tokens"): (
                plan.pipeline.normalization_calibration_tokens
            ),
            _wandb_key(metric_prefix, "job/jumprelu_threshold_group_count"): len(jumprelu_thresholds),
        },
        step=None if wandb_shared_mode else 0,
    )

    cuda_streams: dict[str, torch.cuda.Stream] = {}
    if plan.pipeline.unit_schedule == "parallel":
        cuda_streams = {
            unit.id: torch.cuda.Stream(device=torch.device(device))  # type: ignore[no-untyped-call]
            for unit in plan.units
        }

    pipeline_path = run_dir / "pipeline_metrics.jsonl"
    validation_path = run_dir / "validation_metrics.jsonl"
    validation_events = 0
    latest_validation_rows: dict[str, dict[str, Any]] = {}
    optimizer_loop_started = time.perf_counter()
    try:
        with (
            pipeline_path.open("w", encoding="utf-8") as pipeline_file,
            validation_path.open("w", encoding="utf-8") as validation_file,
        ):
            for shared_step in range(1, plan.steps + 1):
                step_started = time.perf_counter()
                current_batch = stream.next_batch(plan.batch_size_tokens)
                tensors = current_batch["x"]
                shared_metadata = cast(dict[str, Any], current_batch.get("metadata", {}))
                if plan.pipeline.unit_schedule == "parallel":
                    unit_rows = _train_units_parallel(
                        plan,
                        trainers,
                        tensors,
                        shared_metadata,
                        hook_names,
                        cuda_streams,
                        device=torch.device(device),
                    )
                else:
                    unit_rows = _train_units_sequential(
                        plan,
                        trainers,
                        tensors,
                        shared_metadata,
                        hook_names,
                    )
                if device.startswith("cuda") and torch.cuda.is_available():
                    torch.cuda.synchronize(torch.device(device))
                shared_step_seconds = time.perf_counter() - step_started
                pipeline_row = {
                    "step": shared_step,
                    "unit_count": len(plan.units),
                    "unit_schedule": plan.pipeline.unit_schedule,
                    "tokens_per_unit": shared_step * plan.batch_size_tokens,
                    "aggregate_layer_tokens": shared_step * plan.batch_size_tokens * len(plan.units),
                    "shared_step_seconds": shared_step_seconds,
                    "amortized_step_seconds_per_sae": shared_step_seconds / len(plan.units),
                    "aggregate_layer_tokens_per_second": (
                        plan.batch_size_tokens * len(plan.units) / max(shared_step_seconds, 1e-12)
                    ),
                    "refill_happened": bool(shared_metadata.get("refill_happened", False)),
                    "refill_seconds": float(shared_metadata.get("refill_seconds", 0.0)),
                    "buffer_backlog_bytes": int(shared_metadata.get("buffer_backlog_bytes", 0)),
                    "buffer_max_backlog_bytes": int(shared_metadata.get("buffer_max_backlog_bytes", 0)),
                }
                if device.startswith("cuda") and torch.cuda.is_available():
                    pipeline_row.update(
                        {
                            "device_memory_allocated_bytes": int(torch.cuda.memory_allocated(device)),
                            "device_memory_reserved_bytes": int(torch.cuda.memory_reserved(device)),
                            "device_peak_memory_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
                            "device_peak_memory_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
                        }
                    )
                for unit in plan.units:
                    unit_rows[unit.id].update(
                        {
                            "unit_id": unit.id,
                            "shared_step_seconds": shared_step_seconds,
                            "amortized_step_seconds_per_sae": shared_step_seconds / len(plan.units),
                        }
                    )

                validation_due = plan.validation.enabled and (
                    shared_step % plan.validation.every_steps == 0 or shared_step == plan.steps
                )
                validation_rows: dict[str, dict[str, Any]] | None = None
                validation_pipeline_row: dict[str, Any] | None = None
                if validation_due:
                    validation_rows, validation_pipeline_row = _run_shared_validation(
                        config,
                        plan,
                        trainers,
                        hook_names,
                        adapter=adapter,
                        step=shared_step,
                    )
                    validation_events += 1
                    latest_validation_rows = {unit_id: dict(row) for unit_id, row in validation_rows.items()}
                    for unit in plan.units:
                        row = validation_rows[unit.id]
                        is_best = selections[unit.id].consider(row)
                        row.update({"is_best": is_best, **selections[unit.id].as_dict()})
                        if is_best and bool(unit.checkpoint["save_best"]):
                            _save_unit_checkpoint(
                                trainers[unit.id],
                                unit,
                                path=checkpoint_paths[unit.id]["best"],
                                model_config=dict(config.get("model", {})),
                                hook_name=hook_names[unit.activation.key],
                                checkpoint_role="best",
                                normalization_state_id=normalization_groups[unit.id],
                                normalization_scope=plan.pipeline.normalization_scope,
                                normalizer_state_sha256=normalizer_state_sha256[unit.id],
                                selection=selections[unit.id].as_dict(),
                                include_optimizer=bool(unit.checkpoint["best_keep_optimizer"]),
                            )
                    validation_file.write(
                        json.dumps(
                            {
                                "step": shared_step,
                                "pipeline": validation_pipeline_row,
                                "units": validation_rows,
                            },
                            sort_keys=True,
                        )
                        + "\n"
                    )
                    validation_file.flush()

                for unit in plan.units:
                    every_steps = int(unit.checkpoint["every_steps"])
                    if every_steps > 0 and shared_step % every_steps == 0:
                        _save_unit_checkpoint(
                            trainers[unit.id],
                            unit,
                            path=checkpoint_paths[unit.id]["latest"],
                            model_config=dict(config.get("model", {})),
                            hook_name=hook_names[unit.activation.key],
                            checkpoint_role="latest",
                            normalization_state_id=normalization_groups[unit.id],
                            normalization_scope=plan.pipeline.normalization_scope,
                            normalizer_state_sha256=normalizer_state_sha256[unit.id],
                            selection=selections[unit.id].as_dict(),
                        )
                        latest_saved_steps[unit.id] = shared_step

                local_due = (
                    shared_step % plan.logging.local_every_steps == 0 or validation_due or shared_step == plan.steps
                )
                if local_due:
                    for unit in plan.units:
                        metric_files[unit.id].write(json.dumps(unit_rows[unit.id], sort_keys=True) + "\n")
                        metric_files[unit.id].flush()
                    pipeline_file.write(json.dumps(pipeline_row, sort_keys=True) + "\n")
                    pipeline_file.flush()

                wandb_due = (
                    shared_step % plan.logging.wandb_every_steps == 0 or validation_due or shared_step == plan.steps
                )
                if wandb_due:
                    wandb_run.log(
                        _build_wandb_payload(
                            step=shared_step,
                            pipeline_row=pipeline_row,
                            unit_rows=unit_rows,
                            validation_rows=validation_rows,
                            selections=selections,
                            validation_pipeline_row=validation_pipeline_row,
                            metric_prefix=metric_prefix,
                        ),
                        step=None if wandb_shared_mode else shared_step,
                    )
    finally:
        for handle in metric_files.values():
            handle.close()
        wandb_run.finish()
    optimizer_loop_seconds = time.perf_counter() - optimizer_loop_started
    activation_pipeline_seconds = time.perf_counter() - activation_pipeline_started

    unit_summaries: dict[str, Any] = {}
    for unit in plan.units:
        save_final = bool(unit.checkpoint["save_final"])
        if save_final and latest_saved_steps[unit.id] != plan.steps:
            _save_unit_checkpoint(
                trainers[unit.id],
                unit,
                path=checkpoint_paths[unit.id]["latest"],
                model_config=dict(config.get("model", {})),
                hook_name=hook_names[unit.activation.key],
                checkpoint_role="latest",
                normalization_state_id=normalization_groups[unit.id],
                normalization_scope=plan.pipeline.normalization_scope,
                normalizer_state_sha256=normalizer_state_sha256[unit.id],
                selection=selections[unit.id].as_dict(),
            )
            latest_saved_steps[unit.id] = plan.steps
        final_metrics = dict(trainers[unit.id].state.metrics[-1])
        final_validation = latest_validation_rows.get(unit.id, {})
        final_metrics.update(
            {
                "unit_id": unit.id,
                "checkpoint_path": str(checkpoint_paths[unit.id]["latest"]) if save_final else None,
                "latest_checkpoint_path": str(checkpoint_paths[unit.id]["latest"]) if save_final else None,
                "best_checkpoint_path": (
                    str(checkpoint_paths[unit.id]["best"]) if checkpoint_paths[unit.id]["best"].is_file() else None
                ),
                "normalization_group_id": normalization_groups[unit.id],
                "normalization_scope": plan.pipeline.normalization_scope,
                "normalizer_state_sha256": normalizer_state_sha256[unit.id],
                "input_statistics": trainers[unit.id].input_statistics,
                "final_validation_step": final_validation.get("step"),
                "final_validation_mse": final_validation.get("validation_mse"),
                "final_validation_explained_variance": final_validation.get("validation_explained_variance"),
                "final_validation_mean_l0": final_validation.get("validation_mean_l0"),
                "final_validation_dead_feature_ratio": final_validation.get("validation_dead_feature_ratio"),
                **selections[unit.id].as_dict(),
            }
        )
        (units_root / unit.id / "final_metrics.json").write_text(
            json.dumps(final_metrics, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        unit_summaries[unit.id] = final_metrics

    (run_dir / "selection.json").write_text(
        json.dumps(
            {
                "policy": "min_validation_mse",
                "units": {unit_id: selection.as_dict() for unit_id, selection in selections.items()},
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    total_wall_seconds = time.perf_counter() - process_started
    summary = {
        "schema_version": "sae-shared-activation-training.v2",
        "unit_count": len(plan.units),
        "unit_schedule": plan.pipeline.unit_schedule,
        "validation_enabled": plan.validation.enabled,
        "validation_events": validation_events,
        "validation_every_steps": plan.validation.every_steps,
        "validation_tokens_per_unit": plan.validation.token_count,
        "local_metrics_every_steps": plan.logging.local_every_steps,
        "wandb_every_steps": plan.logging.wandb_every_steps,
        "wandb_metric_prefix": metric_prefix,
        "wandb_run_id": wandb_run_id,
        "wandb_run_url": wandb_run_url,
        "activation_count": len(plan.activation_requests),
        "normalization_group_count": len(fitted_normalizers),
        "normalization_scope": plan.pipeline.normalization_scope,
        "normalization_calibration_tokens": plan.pipeline.normalization_calibration_tokens,
        "jumprelu_threshold_group_count": len(jumprelu_thresholds),
        "steps": plan.steps,
        "batch_size_tokens": plan.batch_size_tokens,
        "tokens_per_unit": plan.steps * plan.batch_size_tokens,
        "aggregate_layer_tokens": plan.steps * plan.batch_size_tokens * len(plan.units),
        "model_load_seconds": model_load_seconds,
        "activation_pipeline_seconds": activation_pipeline_seconds,
        "optimizer_loop_seconds": optimizer_loop_seconds,
        "total_wall_seconds": total_wall_seconds,
        "amortized_training_seconds_per_sae": activation_pipeline_seconds / len(plan.units),
        "aggregate_layer_tokens_per_second": (
            plan.steps * plan.batch_size_tokens * len(plan.units) / max(activation_pipeline_seconds, 1e-12)
        ),
        "hook_names": hook_names,
        "unit_ids": [unit.id for unit in plan.units],
        "git_commit": git_commit(),
        "units": unit_summaries,
    }
    if adapter is not None:
        summary["model"] = adapter.name
    (run_dir / "final_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return summary
