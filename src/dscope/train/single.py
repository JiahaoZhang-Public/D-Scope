"""Train one SAE from a single-activation experiment config.

``run_training`` is the logic behind ``dscope train run``: it builds the
configured activation stream, fits input statistics on the first batch, trains
for ``train.steps`` optimizer steps with periodic validation, and writes the
run directory.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, cast

import torch

from dscope.evaluate.monosemanticity import MonosemanticityConfig
from dscope.models.base import ModelAdapter
from dscope.runtime import git_commit
from dscope.sae.base import SAEType
from dscope.sae.checkpoint import load_checkpoint
from dscope.sae.normalize import CenterEstimator, NormalizationType
from dscope.train.io import persist_run_config, write_json, write_report
from dscope.train.logging import init_wandb, require_wandb
from dscope.train.producer import load_configured_adapter
from dscope.train.streams.base import ActivationStream
from dscope.train.streams.factory import PreloadedActivationStream, build_stream_factory
from dscope.train.trainer import SAEComputeDtype, SAETrainer, SAETrainerConfig, TrainingState


def build_trainer_config(config: dict[str, Any]) -> SAETrainerConfig:
    """Build trainer config from merged experiment config."""
    activation = config.get("activation", {})
    sae = config.get("sae", {})
    train = config.get("train", {})
    normalization = config.get("normalization", {})
    runtime = config.get("runtime", {})
    input_dim = int(activation.get("hidden_dim", runtime.get("synthetic_hidden_dim", 16)))
    return SAETrainerConfig(
        input_dim=input_dim,
        sae_type=cast(SAEType, str(sae.get("type", "topk"))),
        expansion_factor=int(sae.get("expansion_factor", 16)),
        top_k=int(sae.get("top_k", 64)),
        auxk_coef=float(sae.get("auxk_coef", 0.03125 if sae.get("type", "topk") == "topk" else 0.0)),
        sparsity_coefficient=float(sae.get("sparsity_coefficient", 0.0)),
        sparsity_warmup_steps=int(train.get("sparsity_warmup_steps", 10_000)),
        jumprelu_initial_threshold=float(sae.get("jumprelu_initial_threshold", 1e-3)),
        jumprelu_bandwidth=float(sae.get("jumprelu_bandwidth", 1e-3)),
        jumprelu_initial_l0=(None if sae.get("jumprelu_initial_l0") is None else int(sae["jumprelu_initial_l0"])),
        jumprelu_threshold_calibration_tokens=int(sae.get("jumprelu_threshold_calibration_tokens", 4096)),
        examples_until_dead=int(sae.get("examples_until_dead", 256_000)),
        lr=float(train.get("lr", 1e-4)),
        decoder_unit_norm=bool(sae.get("decoder_unit_norm", True)),
        normalization_type=cast(NormalizationType, str(normalization.get("type", "mean_scalar_norm"))),
        normalization_center=cast(CenterEstimator, str(normalization.get("center", "mean"))),
        geometric_median_max_iter=int(normalization.get("geometric_median_max_iter", 128)),
        geometric_median_tol=float(normalization.get("geometric_median_tol", 1e-5)),
        compute_dtype=cast(SAEComputeDtype, str(train.get("compute_dtype", "fp32"))),
        optimizer_fused=bool(train.get("optimizer_fused", False)),
        device=str(runtime.get("device", "cpu")),
    )


def _serializable_metadata(value: Any) -> Any:
    """Convert checkpoint metadata values to portable Python containers."""
    if hasattr(value, "detach") and hasattr(value, "cpu"):
        return value.detach().cpu().tolist()
    if isinstance(value, dict):
        return {str(key): _serializable_metadata(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_serializable_metadata(item) for item in value]
    return value


def _latest_chunk_metadata(trainer: SAETrainer) -> dict[str, Any]:
    chunks = trainer.last_batch_metadata.get("chunk_metadata", [])
    if isinstance(chunks, list) and chunks:
        chunk = chunks[-1]
        if isinstance(chunk, dict):
            return chunk
    return {}


def _first_timestep(value: Any) -> Any:
    serialized = _serializable_metadata(value)
    if isinstance(serialized, list) and serialized:
        return serialized[0]
    return serialized


def build_checkpoint_metadata(
    config: dict[str, Any],
    trainer: SAETrainer,
    *,
    batch_size_tokens: int,
) -> dict[str, Any]:
    """Build checkpoint metadata from config and latest runtime observations."""
    chunk_metadata = _latest_chunk_metadata(trainer)
    return {
        "unit_id": config.get("experiment", {}).get("name"),
        "model_name": config.get("model", {}).get("type"),
        "model_checkpoint": config.get("model", {}).get("checkpoint"),
        "activation_source": config.get("activation", {}).get("source"),
        "hook_name": chunk_metadata.get("hook_name", config.get("activation", {}).get("hook_name")),
        "layer_id": config.get("activation", {}).get("layer"),
        "top_k": config.get("sae", {}).get("top_k"),
        "sae_type": config.get("sae", {}).get("type", "topk"),
        "sparsity_coefficient": config.get("sae", {}).get("sparsity_coefficient", 0.0),
        "sparsity_warmup_steps": config.get("train", {}).get("sparsity_warmup_steps", 10_000),
        "auxk_coef": config.get("sae", {}).get("auxk_coef"),
        "auxk_enabled": float(config.get("sae", {}).get("auxk_coef", 0.0)) > 0,
        "examples_until_dead": config.get("sae", {}).get("examples_until_dead"),
        "input_transform": config.get("normalization", {}).get("type"),
        "input_center": config.get("normalization", {}).get("center", "mean"),
        "input_statistics": trainer.input_statistics,
        "outlier_severity_gamma": trainer.input_statistics.get("outlier_severity_gamma"),
        "learning_rate": config.get("train", {}).get("lr"),
        "sae_compute_dtype": config.get("train", {}).get("compute_dtype", "fp32"),
        "optimizer_fused": config.get("train", {}).get("optimizer_fused", False),
        "steps_completed": trainer.state.steps_completed,
        "tokens_seen": trainer.state.tokens_seen,
        "sae_batch_size": batch_size_tokens,
        "prompt_dataset_version": config.get("data", {}).get("prompt_path"),
        "git_commit": git_commit(),
        "num_inference_steps": config.get("inference", {}).get("num_inference_steps"),
        "scheduler_config": _serializable_metadata(
            chunk_metadata.get(
                "scheduler_config",
                config.get("inference", {}).get("scheduler_config"),
            )
        ),
        "one_step_timestep": _first_timestep(
            chunk_metadata.get("timesteps", config.get("inference", {}).get("timestep"))
        ),
    }


def _build_resumed_trainer(config: dict[str, Any], checkpoint_path: str) -> SAETrainer:
    """Restore trainer, optimizer, normalizer, and counters from a checkpoint."""
    bundle = load_checkpoint(checkpoint_path, map_location="cpu")
    checkpoint_config = bundle.sae.config
    activation_config = config.setdefault("activation", {})
    configured_dim = activation_config.get("hidden_dim")
    if configured_dim is None:
        activation_config["hidden_dim"] = checkpoint_config.input_dim
    elif int(configured_dim) != checkpoint_config.input_dim:
        raise ValueError(
            "resume checkpoint input_dim does not match config activation.hidden_dim: "
            f"{checkpoint_config.input_dim} != {configured_dim}"
        )

    trainer_config = build_trainer_config(config)
    checkpoint_sae_type = str(bundle.metadata.get("sae_type", "topk"))
    if trainer_config.sae_type != checkpoint_sae_type:
        raise ValueError("resume checkpoint SAE type does not match config")
    if trainer_config.expansion_factor != checkpoint_config.expansion_factor:
        raise ValueError("resume checkpoint expansion_factor does not match config")
    if trainer_config.sae_type == "topk" and trainer_config.top_k != getattr(checkpoint_config, "top_k", None):
        raise ValueError("resume checkpoint top_k does not match config")
    if trainer_config.decoder_unit_norm != checkpoint_config.decoder_unit_norm:
        raise ValueError("resume checkpoint decoder_unit_norm does not match config")

    trainer_state = dict(bundle.trainer_state)
    dead_tracker_state = trainer_state.pop("dead_tracker", None)
    state = TrainingState(
        steps_completed=int(trainer_state.get("steps_completed", 0)),
        tokens_seen=int(trainer_state.get("tokens_seen", 0)),
        metrics=list(trainer_state.get("metrics", [])),
    )
    trainer = SAETrainer(
        trainer_config,
        sae=bundle.sae,
        normalizer=bundle.normalizer,
        state=state,
    )
    if bundle.optimizer_state is not None:
        trainer.optimizer.load_state_dict(bundle.optimizer_state)
    if isinstance(dead_tracker_state, dict):
        trainer.dead_tracker.load_state_dict(dead_tracker_state)
    return trainer


def _read_existing_metrics(path: Path) -> list[dict[str, Any]]:
    """Read existing JSONL metrics when resuming in-place."""
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            loaded = json.loads(line)
            if isinstance(loaded, dict):
                rows.append(loaded)
    return rows


def build_validation_settings(
    config: dict[str, Any],
) -> dict[str, Any]:
    """Build validation sizing and MS settings from config."""
    validation = config.get("validation", {})
    stream_config = config.get("stream", {})
    batch_size_tokens = int(stream_config.get("batch_size_tokens", 4096))
    validation_batch_size_tokens = int(validation.get("batch_size_tokens", batch_size_tokens))
    prompt_count_value = validation.get("prompt_count")
    prompt_count = None if prompt_count_value is None else int(prompt_count_value)
    token_count = validation.get("token_count")
    if prompt_count is not None:
        tokens_per_prompt = int(validation.get("tokens_per_prompt", validation_batch_size_tokens))
        token_count = prompt_count * tokens_per_prompt
    validation_tokens = None if token_count is None else int(token_count)
    validation_batches = int(validation.get("batches", 1))
    if validation_tokens is not None:
        validation_batches = math.ceil(validation_tokens / max(validation_batch_size_tokens, 1))
    ms_config = _build_ms_config(validation.get("ms"))
    _reject_external_openclip_ms(validation.get("external_openclip_ms"))
    return {
        "batch_size_tokens": validation_batch_size_tokens,
        "batches": validation_batches,
        "token_count": validation_tokens,
        "prompt_count": prompt_count,
        "every_steps": int(validation.get("every_steps", 1)),
        "ms_config": ms_config,
        "prompt_batch_size": int(
            validation.get("prompt_batch_size", config.get("runtime", {}).get("prompt_batch_size", 1))
        ),
    }


def _build_ms_config(config: Any) -> MonosemanticityConfig | None:
    """Build optional validation MS config."""
    if config is False or config is None:
        return None
    if not isinstance(config, dict):
        raise TypeError("validation.ms must be a mapping, false, or null")
    enabled = bool(config.get("enabled", True))
    if not enabled:
        return None
    return MonosemanticityConfig(
        enabled=True,
        max_tokens=int(config.get("max_tokens", 8192)),
        max_features=int(config.get("max_features", 128)),
        top_units=int(config.get("top_units", 16)),
        min_units=int(config.get("min_units", 2)),
    )


def _reject_external_openclip_ms(config: Any) -> None:
    """Reject ``validation.external_openclip_ms``; the OpenCLIP-MS evaluator is not part of D-Scope."""
    if config is False or config is None:
        return
    if not isinstance(config, dict):
        raise TypeError("validation.external_openclip_ms must be a mapping, false, or null")
    if bool(config.get("enabled", False)):
        raise ValueError(
            "validation.external_openclip_ms is not supported: the OpenCLIP-MS evaluator was not ported "
            "to D-Scope; set validation.external_openclip_ms.enabled to false"
        )


def run_training(config: dict[str, Any], *, output_dir: str | Path | None = None) -> dict[str, Any]:
    """Run one SAE training job and persist outputs."""
    # A W&B block that cannot run fails here, before any output or model exists.
    require_wandb(config)
    validation_settings = build_validation_settings(config)
    train = config.get("train", {})
    stream_config = config.get("stream", {})
    checkpoint_config = config.get("checkpoint", {})
    experiment = config.get("experiment", {})
    runtime = config.get("runtime", {})
    run_dir = Path(output_dir or runtime.get("output_dir", "runs/sae_run"))
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "checkpoints").mkdir(exist_ok=True)
    resume_from = checkpoint_config.get("resume_from")
    if resume_from is not None and not isinstance(resume_from, str):
        raise TypeError("checkpoint.resume_from must be a path string")
    resumed_trainer: SAETrainer | None = None
    if resume_from is not None:
        resumed_trainer = _build_resumed_trainer(config, resume_from)
    persist_run_config(config, run_dir)

    model_adapter: ModelAdapter | None = None
    model_load_seconds = 0.0
    model_memory: dict[str, int] = {}
    if not bool(runtime.get("synthetic", False)) and config.get("model", {}).get("type") != "synthetic":
        device = torch.device(str(runtime.get("device", "cuda")))
        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize(device)
        load_start = time.perf_counter()
        model_adapter = load_configured_adapter(config)
        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(device)
            model_memory = {
                "model_memory_allocated_bytes": int(torch.cuda.memory_allocated(device)),
                "model_memory_reserved_bytes": int(torch.cuda.memory_reserved(device)),
                "model_peak_memory_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
                "model_peak_memory_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
            }
        model_load_seconds = time.perf_counter() - load_start

    if resumed_trainer is None and "seed" in train:
        torch.manual_seed(int(train["seed"]))
    stream_factory = build_stream_factory(config, adapter=model_adapter)
    batch_size_tokens = int(stream_config.get("batch_size_tokens", 4096))
    train_stream: ActivationStream = stream_factory(0)
    calibration_batch: dict[str, Any] | None = None
    if resumed_trainer is None:
        calibration_batch = train_stream.next_batch(batch_size_tokens)
        activation_config = config.setdefault("activation", {})
        observed_dim = int(calibration_batch["x"].shape[1])
        configured_dim = activation_config.get("hidden_dim")
        if configured_dim is None:
            activation_config["hidden_dim"] = observed_dim
        elif int(configured_dim) != observed_dim:
            raise ValueError(
                f"config activation.hidden_dim does not match calibration batch: {configured_dim} != {observed_dim}"
            )
        persist_run_config(config, run_dir)
        train_stream = PreloadedActivationStream(calibration_batch, train_stream)

    trainer = resumed_trainer or SAETrainer(build_trainer_config(config))
    if calibration_batch is not None:
        input_statistics = trainer.fit_input_statistics(calibration_batch["x"])
        write_json(run_dir / "input_statistics.json", input_statistics)
    wandb_run = init_wandb(config, run_dir=run_dir)
    target_steps = int(train.get("steps", 100_000))
    steps = target_steps - trainer.state.steps_completed if resume_from is not None else target_steps
    if steps < 0:
        raise ValueError(
            f"resume checkpoint is already past train.steps: {trainer.state.steps_completed} > {target_steps}"
        )
    checkpoint_every_steps = int(checkpoint_config.get("every_steps", 0) or 0)
    checkpoint_path = run_dir / "checkpoints" / "sae_checkpoint.pt"
    metrics_path = run_dir / "metrics.jsonl"
    metrics_rows = _read_existing_metrics(metrics_path) if resume_from else []
    if resume_from is not None and not metrics_rows:
        metrics_rows = [dict(row) for row in trainer.state.metrics if isinstance(row, dict)]

    def save_current_checkpoint() -> None:
        trainer.save(
            str(checkpoint_path),
            metadata=build_checkpoint_metadata(
                config,
                trainer,
                batch_size_tokens=batch_size_tokens,
            ),
            include_optimizer=bool(checkpoint_config.get("keep_optimizer", True)),
        )

    with metrics_path.open("a" if resume_from else "w", encoding="utf-8") as metrics_file:

        def on_metric(row: dict[str, Any]) -> None:
            save_for_checkpoint_interval = checkpoint_every_steps > 0 and row["step"] % checkpoint_every_steps == 0
            if save_for_checkpoint_interval:
                save_current_checkpoint()
            wandb_run.log(row)
            metrics_rows.append(row)
            metrics_file.write(json.dumps(row, sort_keys=True) + "\n")
            metrics_file.flush()

        try:
            if steps > 0:
                trainer.train_steps(
                    train_stream,
                    steps=steps,
                    batch_size_tokens=batch_size_tokens,
                    validation_stream=build_stream_factory(
                        config,
                        split="validation",
                        max_records=cast(int | None, validation_settings["prompt_count"]),
                        shuffle=False,
                        buffer_tokens=cast(int, validation_settings["batch_size_tokens"]),
                        prompt_batch_size=cast(int, validation_settings["prompt_batch_size"]),
                        adapter=model_adapter,
                    )(10_000),
                    validation_batch_size_tokens=cast(int, validation_settings["batch_size_tokens"]),
                    validation_batches=cast(int, validation_settings["batches"]),
                    validation_tokens=cast(int | None, validation_settings["token_count"]),
                    validation_prompt_count=cast(int | None, validation_settings["prompt_count"]),
                    validation_every_steps=cast(int, validation_settings["every_steps"]),
                    validation_ms_config=cast(
                        MonosemanticityConfig | None,
                        validation_settings["ms_config"],
                    ),
                    metric_callback=on_metric,
                )
        finally:
            wandb_run.finish()

    if not metrics_rows:
        raise RuntimeError("training produced no metrics")

    final_metrics = dict(metrics_rows[-1])
    save_current_checkpoint()
    final_metrics["checkpoint_path"] = str(checkpoint_path)
    final_metrics["git_commit"] = git_commit()
    final_metrics["input_statistics"] = trainer.input_statistics
    final_metrics["outlier_severity_gamma"] = trainer.input_statistics.get("outlier_severity_gamma")
    final_metrics["model_load_seconds"] = model_load_seconds
    final_metrics.update(model_memory)
    write_json(run_dir / "final_metrics.json", final_metrics)
    write_report(
        run_dir / "report.md",
        title=f"{experiment.get('name', 'SAE run')} Training Report",
        metrics=final_metrics,
        next_milestone="Inspect the checkpoint with `dscope evaluate checkpoint --sae <run directory>`.",
    )
    return final_metrics
