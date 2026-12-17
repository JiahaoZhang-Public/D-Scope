"""SAE training loop."""

from __future__ import annotations

import time
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

import torch
from torch import Tensor

from dscope.evaluate.metrics import compute_reconstruction_metrics
from dscope.evaluate.monosemanticity import (
    MonosemanticityConfig,
    compute_activation_ms,
)
from dscope.sae.auxk import DeadFeatureTracker
from dscope.sae.base import SAEType, mean_l0
from dscope.sae.checkpoint import save_checkpoint
from dscope.sae.factory import SAEModel, build_sae, sae_type_of
from dscope.sae.jumprelu import JumpReLUSAE
from dscope.sae.losses import mse_loss
from dscope.sae.normalize import (
    ActivationNormalizer,
    CenterEstimator,
    NormalizationType,
    NormalizerConfig,
    uses_raw_activation_space,
)
from dscope.train.streams.base import ActivationStream

SAEComputeDtype = Literal["fp32", "bf16"]


@dataclass(frozen=True)
class SAETrainerConfig:
    """SAE trainer configuration."""

    input_dim: int
    sae_type: SAEType = "topk"
    expansion_factor: int = 16
    top_k: int = 64
    auxk_coef: float = 0.03125
    sparsity_coefficient: float = 0.0
    sparsity_warmup_steps: int = 10_000
    jumprelu_initial_threshold: float = 1e-3
    jumprelu_bandwidth: float = 1e-3
    jumprelu_initial_l0: int | None = None
    jumprelu_threshold_calibration_tokens: int = 4096
    examples_until_dead: int = 256_000
    lr: float = 1e-4
    decoder_unit_norm: bool = True
    normalization_type: NormalizationType = "mean_scalar_norm"
    normalization_center: CenterEstimator = "mean"
    geometric_median_max_iter: int = 128
    geometric_median_tol: float = 1e-5
    compute_dtype: SAEComputeDtype = "fp32"
    optimizer_fused: bool = False
    device: str = "cpu"

    def __post_init__(self) -> None:
        if self.sae_type not in ("topk", "vanilla_l1", "jumprelu"):
            raise ValueError(f"unsupported SAE type: {self.sae_type}")
        if self.compute_dtype not in ("fp32", "bf16"):
            raise ValueError(f"unsupported SAE compute dtype: {self.compute_dtype}")
        if self.sparsity_coefficient < 0:
            raise ValueError("sparsity_coefficient cannot be negative")
        if self.sparsity_warmup_steps < 0:
            raise ValueError("sparsity_warmup_steps cannot be negative")
        if self.jumprelu_initial_threshold <= 0 or self.jumprelu_bandwidth <= 0:
            raise ValueError("JumpReLU threshold and bandwidth must be positive")
        if self.jumprelu_initial_l0 is not None and self.jumprelu_initial_l0 <= 0:
            raise ValueError("jumprelu_initial_l0 must be positive")
        if self.jumprelu_threshold_calibration_tokens <= 0:
            raise ValueError("jumprelu_threshold_calibration_tokens must be positive")
        if self.sae_type != "topk" and self.auxk_coef != 0:
            raise ValueError("AuxK is supported only for TopK SAE")
        if self.sae_type == "topk" and self.sparsity_coefficient != 0:
            raise ValueError("TopK sparsity is controlled by K, not a sparsity coefficient")

    def as_dict(self) -> dict[str, Any]:
        """Return serializable config."""
        return asdict(self)


@dataclass
class TrainingState:
    """Mutable training counters."""

    steps_completed: int = 0
    tokens_seen: int = 0
    metrics: list[dict[str, Any]] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        """Return serializable state."""
        return asdict(self)


@dataclass(frozen=True)
class PendingSAEUpdate:
    """Detached outputs from one enqueued optimizer update awaiting metrics."""

    loss: Tensor
    reconstruction_loss: Tensor
    auxk_loss: Tensor
    sparsity_loss: Tensor
    mean_l0: Tensor
    effective_sparsity_coefficient: float
    x: Tensor
    x_hat: Tensor
    batch_metadata: dict[str, Any]


@dataclass
class ValidationMoments:
    """Mergeable reconstruction moments for shared held-out validation."""

    total_values: int = 0
    target_sum: float = 0.0
    target_sum_squares: float = 0.0
    residual_sum: float = 0.0
    residual_sum_squares: float = 0.0
    positive_assignments: int = 0

    def add(self, other: ValidationMoments) -> None:
        """Accumulate one validation batch."""
        self.total_values += other.total_values
        self.target_sum += other.target_sum
        self.target_sum_squares += other.target_sum_squares
        self.residual_sum += other.residual_sum
        self.residual_sum_squares += other.residual_sum_squares
        self.positive_assignments += other.positive_assignments

    def metrics(self, *, input_dim: int) -> dict[str, float]:
        """Return aggregate MSE, explained variance, and token count."""
        if self.total_values <= 0:
            raise RuntimeError("validation produced no activations")
        mse = self.residual_sum_squares / self.total_values
        target_mean = self.target_sum / self.total_values
        residual_mean = self.residual_sum / self.total_values
        target_var = max(self.target_sum_squares / self.total_values - target_mean**2, 1e-12)
        residual_var = self.residual_sum_squares / self.total_values - residual_mean**2
        return {
            "validation_mse": mse,
            "validation_explained_variance": 1.0 - residual_var / target_var,
            "validation_tokens": float(self.total_values // input_dim),
            "validation_mean_l0": self.positive_assignments / max(self.total_values // input_dim, 1),
        }


class SAETrainer:
    """Train a supported SAE family from an activation stream."""

    def __init__(
        self,
        config: SAETrainerConfig,
        *,
        sae: SAEModel | None = None,
        normalizer: ActivationNormalizer | None = None,
        optimizer: torch.optim.Optimizer | None = None,
        state: TrainingState | None = None,
    ) -> None:
        self.config = config
        self.device = torch.device(config.device)
        self.sae = (
            sae
            or build_sae(
                sae_type=config.sae_type,
                input_dim=config.input_dim,
                expansion_factor=config.expansion_factor,
                top_k=config.top_k,
                decoder_unit_norm=config.decoder_unit_norm,
                jumprelu_initial_threshold=config.jumprelu_initial_threshold,
                jumprelu_bandwidth=config.jumprelu_bandwidth,
                jumprelu_initial_l0=config.jumprelu_initial_l0,
            )
        ).to(self.device)
        if sae_type_of(self.sae) != config.sae_type:
            raise ValueError("provided SAE family does not match trainer config")
        if config.compute_dtype == "bf16":
            if self.device.type != "cuda" or not torch.cuda.is_available():
                raise RuntimeError("BF16 SAE compute requires a visible CUDA or ROCm GPU")
            if not torch.cuda.is_bf16_supported():
                raise RuntimeError("BF16 SAE compute is not supported by the selected GPU")
        self.normalizer = normalizer or ActivationNormalizer(
            NormalizerConfig(
                type=config.normalization_type,
                center=config.normalization_center,
                geometric_median_max_iter=config.geometric_median_max_iter,
                geometric_median_tol=config.geometric_median_tol,
            )
        )
        if self.normalizer.fitted and self.config.normalization_type == "mean_center":
            if self.normalizer.mean is None:
                raise RuntimeError("mean_center normalizer did not estimate a center")
            self.sae.initialize_activation_bias(self.normalizer.mean)
        if optimizer is not None:
            self.optimizer = optimizer
        else:
            optimizer_kwargs: dict[str, Any] = {}
            if config.optimizer_fused:
                if self.device.type != "cuda" or not torch.cuda.is_available():
                    raise RuntimeError("fused AdamW requires a visible CUDA or ROCm GPU")
                optimizer_kwargs["fused"] = True
            self.optimizer = torch.optim.AdamW(self.sae.parameters(), lr=config.lr, **optimizer_kwargs)
        self.state = state or TrainingState()
        self.last_batch_metadata: dict[str, Any] = {}
        self.input_statistics: dict[str, float | int | str | None] = self.normalizer.input_statistics()
        self.dead_tracker = DeadFeatureTracker(
            self.sae.config.n_features,
            examples_until_dead=config.examples_until_dead,
            device=self.device,
        )

    def train_steps(
        self,
        stream: ActivationStream,
        *,
        steps: int,
        batch_size_tokens: int,
        validation_stream: ActivationStream | None = None,
        validation_batch_size_tokens: int | None = None,
        validation_batches: int = 1,
        validation_tokens: int | None = None,
        validation_prompt_count: int | None = None,
        validation_every_steps: int = 1,
        validation_ms_config: MonosemanticityConfig | None = None,
        metric_callback: Callable[[dict[str, Any]], None] | None = None,
    ) -> list[dict[str, Any]]:
        """Train for a fixed number of optimizer steps."""
        if steps <= 0:
            raise ValueError("steps must be positive")
        if validation_every_steps <= 0:
            raise ValueError("validation_every_steps must be positive")
        start_index = len(self.state.metrics)
        target_step = self.state.steps_completed + steps
        for _ in range(steps):
            self._synchronize_device()
            step_start = time.perf_counter()
            batch = stream.next_batch(batch_size_tokens)
            self._synchronize_device()
            stream_seconds = time.perf_counter() - step_start
            update_start = time.perf_counter()
            pending = self.enqueue_update(batch, batch_size_tokens=batch_size_tokens)
            self._synchronize_device()
            update_seconds = time.perf_counter() - update_start
            step_seconds = time.perf_counter() - step_start
            metrics = self.finalize_update(
                pending,
                update_seconds=update_seconds,
                stream_seconds=stream_seconds,
                step_seconds=step_seconds,
            )
            if validation_stream is not None and (
                self.state.steps_completed % validation_every_steps == 0 or self.state.steps_completed == target_step
            ):
                metrics.update(
                    self.validate(
                        validation_stream,
                        batch_size_tokens=validation_batch_size_tokens or batch_size_tokens,
                        batches=validation_batches,
                        token_count=validation_tokens,
                        prompt_count=validation_prompt_count,
                        ms_config=validation_ms_config,
                    ),
                )
            if metric_callback is not None:
                metric_callback(metrics)
        return self.state.metrics[start_index:]

    def enqueue_update(self, batch: dict[str, Any], *, batch_size_tokens: int) -> PendingSAEUpdate:
        """Enqueue one optimizer update on the current device/stream without synchronizing."""
        self.last_batch_metadata = dict(batch.get("metadata", {}))
        x = self._prepare_x(batch["x"])
        if x.shape[0] != batch_size_tokens:
            raise ValueError(f"stream returned {x.shape[0]} tokens, expected {batch_size_tokens}")
        if self.normalizer.n_samples == 0:
            self.fit_input_statistics(x)
        x_model = self._model_space_input(x)
        self.optimizer.zero_grad(set_to_none=True)
        dead_feature_mask = self.dead_tracker.dead_mask if self.config.auxk_coef > 0 else None
        with self._autocast_context():
            output = self.sae(x_model, dead_feature_mask=dead_feature_mask)
            reconstruction_loss = mse_loss(output.x_hat, x_model)
            effective_sparsity_coefficient = self._effective_sparsity_coefficient()
            loss = (
                reconstruction_loss
                + self.config.auxk_coef * output.auxk_loss
                + effective_sparsity_coefficient * output.sparsity_loss
            )
        loss.backward()
        self.optimizer.step()
        if self.config.decoder_unit_norm:
            self.sae.normalize_decoder_columns()
        if self.config.sae_type == "topk":
            active_values = output.acts.gather(1, output.active_feature_indices)
            positive_indices = output.active_feature_indices[active_values > 0]
            self.dead_tracker.update(positive_indices.detach(), batch_tokens=x.shape[0])
            batch_mean_l0 = (active_values > 0).sum(dim=-1).float().mean()
        else:
            self.dead_tracker.update_from_activations(output.acts.detach())
            batch_mean_l0 = mean_l0(output.acts.detach())
        self.state.steps_completed += 1
        self.state.tokens_seen += x.shape[0]
        return PendingSAEUpdate(
            loss=loss.detach(),
            reconstruction_loss=reconstruction_loss.detach(),
            auxk_loss=output.auxk_loss.detach(),
            sparsity_loss=output.sparsity_loss.detach(),
            mean_l0=batch_mean_l0,
            effective_sparsity_coefficient=effective_sparsity_coefficient,
            x=x_model.detach(),
            x_hat=output.x_hat.detach(),
            batch_metadata=dict(batch.get("metadata", {})),
        )

    def finalize_update(
        self,
        pending: PendingSAEUpdate,
        *,
        update_seconds: float,
        stream_seconds: float,
        step_seconds: float,
    ) -> dict[str, Any]:
        """Build and retain metrics after an enqueued update has completed."""
        metrics = self._build_train_metrics(
            loss=pending.loss,
            reconstruction_loss=pending.reconstruction_loss,
            auxk_loss=pending.auxk_loss,
            sparsity_loss=pending.sparsity_loss,
            batch_mean_l0=pending.mean_l0,
            effective_sparsity_coefficient=pending.effective_sparsity_coefficient,
            x=pending.x,
            x_hat=pending.x_hat,
            batch_metadata=pending.batch_metadata,
            update_seconds=update_seconds,
            stream_seconds=stream_seconds,
            step_seconds=step_seconds,
        )
        self.state.metrics.append(metrics)
        return metrics

    def retain_latest_metric(self) -> None:
        """Bound in-memory and checkpoint metric history to the latest row."""
        if self.state.metrics:
            self.state.metrics[:] = self.state.metrics[-1:]

    @torch.no_grad()
    def validation_moments(self, x: Any) -> ValidationMoments:
        """Evaluate one held-out tensor batch without mutating trainer state."""
        prepared = self._prepare_x(x)
        x_model = self._model_space_input(prepared)
        with self._autocast_context():
            output = self.sae(x_model)
        residual = x_model - output.x_hat
        return ValidationMoments(
            total_values=residual.numel(),
            target_sum=float(x_model.sum().detach().cpu().item()),
            target_sum_squares=float(x_model.square().sum().detach().cpu().item()),
            residual_sum=float(residual.sum().detach().cpu().item()),
            residual_sum_squares=float(residual.square().sum().detach().cpu().item()),
            positive_assignments=int((output.acts > 0).sum().detach().cpu().item()),
        )

    @torch.no_grad()
    def validate(
        self,
        stream: ActivationStream,
        *,
        batch_size_tokens: int,
        batches: int,
        token_count: int | None = None,
        prompt_count: int | None = None,
        ms_config: MonosemanticityConfig | None = None,
    ) -> dict[str, float]:
        """Compute validation metrics over stream batches."""
        if batches <= 0:
            raise ValueError("batches must be positive")
        if token_count is not None and token_count <= 0:
            raise ValueError("token_count must be positive")

        remaining = token_count
        total_values = 0
        target_sum = 0.0
        target_sum_squares = 0.0
        residual_sum = 0.0
        residual_sum_squares = 0.0
        positive_assignments = 0
        ms_weighted_sum = 0.0
        ms_feature_count = 0
        ms_token_count = 0
        ms_remaining = 0 if ms_config is None else ms_config.max_tokens
        for _ in range(batches):
            current_batch_size = batch_size_tokens if remaining is None else min(batch_size_tokens, remaining)
            batch = stream.next_batch(current_batch_size)
            x = self._prepare_x(batch["x"])
            x_model = self._model_space_input(x)
            with self._autocast_context():
                output = self.sae(x_model)
            residual = x_model - output.x_hat
            total_values += residual.numel()
            target_sum += float(x_model.sum().detach().cpu().item())
            target_sum_squares += float(x_model.square().sum().detach().cpu().item())
            residual_sum += float(residual.sum().detach().cpu().item())
            residual_sum_squares += float(residual.square().sum().detach().cpu().item())
            positive_assignments += int((output.acts > 0).sum().detach().cpu().item())

            if ms_config is not None and ms_remaining > 0:
                sample_tokens = min(ms_remaining, x_model.shape[0])
                batch_ms = compute_activation_ms(
                    x_model[:sample_tokens].detach(),
                    output.acts[:sample_tokens].detach(),
                    ms_config,
                )
                if batch_ms.feature_count > 0:
                    ms_weighted_sum += batch_ms.ms * batch_ms.feature_count
                    ms_feature_count += batch_ms.feature_count
                    ms_token_count += batch_ms.token_count
                ms_remaining -= sample_tokens
            if remaining is not None:
                remaining -= current_batch_size
                if remaining <= 0:
                    break
        if total_values == 0:
            raise RuntimeError("validation produced no activations")

        mse = residual_sum_squares / total_values
        target_mean = target_sum / total_values
        residual_mean = residual_sum / total_values
        target_var = max(target_sum_squares / total_values - target_mean**2, 1e-12)
        residual_var = residual_sum_squares / total_values - residual_mean**2
        metrics: dict[str, float] = {
            "validation_mse": mse,
            "validation_explained_variance": 1.0 - residual_var / target_var,
            "validation_tokens": float(total_values // self.config.input_dim),
            "validation_mean_l0": positive_assignments / max(total_values // self.config.input_dim, 1),
        }
        if prompt_count is not None:
            metrics["validation_prompt_count"] = float(prompt_count)
        if ms_config is not None:
            metrics["validation_ms"] = ms_weighted_sum / ms_feature_count if ms_feature_count > 0 else float("nan")
            metrics["validation_ms_feature_count"] = float(ms_feature_count)
            metrics["validation_ms_token_count"] = float(ms_token_count)
        return metrics

    def save(
        self,
        path: str,
        *,
        metadata: dict[str, Any],
        include_optimizer: bool = True,
    ) -> None:
        """Save a checkpoint."""
        save_checkpoint(
            path,
            sae=self.sae,
            normalizer=self.normalizer,
            metadata=metadata,
            trainer_state={
                **self.state.as_dict(),
                "dead_tracker": self.dead_tracker.state_dict(),
            },
            optimizer=self.optimizer if include_optimizer else None,
        )

    def _prepare_x(self, x: Any) -> Tensor:
        if not isinstance(x, Tensor):
            raise TypeError("stream batch 'x' must be a torch.Tensor")
        if x.ndim != 2:
            raise ValueError("stream batch 'x' must be shaped [tokens, hidden]")
        return x.to(self.device).float()

    def fit_input_statistics(self, x: Any) -> dict[str, float | int | str | None]:
        """Fit activation statistics and initialize the SAE center if requested."""
        prepared = self._prepare_x(x)
        self.normalizer.fit(prepared)
        if self.config.normalization_type == "mean_center":
            if self.normalizer.mean is None:
                raise RuntimeError("mean_center normalizer did not estimate a center")
            self.sae.initialize_activation_bias(self.normalizer.mean)
        self._initialize_jumprelu_threshold(prepared)
        self.input_statistics = self.normalizer.input_statistics()
        self._record_jumprelu_initialization()
        return dict(self.input_statistics)

    @torch.no_grad()
    def initialize_sae_from_calibration(
        self,
        x: Any,
        *,
        jumprelu_threshold: float | None = None,
    ) -> dict[str, float | int | str | None]:
        """Initialize SAE state that depends on a pre-fitted shared normalizer."""
        if not self.normalizer.fitted:
            raise RuntimeError("shared normalizer must be fitted before SAE calibration")
        prepared = self._prepare_x(x)
        if jumprelu_threshold is not None:
            if not isinstance(self.sae, JumpReLUSAE):
                raise ValueError("a shared JumpReLU threshold was provided to a non-JumpReLU SAE")
            self.sae.initialize_threshold(jumprelu_threshold)
        else:
            self._initialize_jumprelu_threshold(prepared)
        self.input_statistics = self.normalizer.input_statistics()
        self._record_jumprelu_initialization()
        return dict(self.input_statistics)

    def _initialize_jumprelu_threshold(self, raw: Tensor) -> None:
        if not isinstance(self.sae, JumpReLUSAE) or self.config.jumprelu_initial_l0 is None:
            return
        model_input = self._model_space_input(raw)
        self.sae.initialize_threshold_for_l0(
            model_input,
            target_l0=self.config.jumprelu_initial_l0,
            max_tokens=self.config.jumprelu_threshold_calibration_tokens,
        )

    def _record_jumprelu_initialization(self) -> None:
        if not isinstance(self.sae, JumpReLUSAE):
            return
        self.input_statistics.update(
            {
                "jumprelu_initial_l0": self.config.jumprelu_initial_l0,
                "jumprelu_initial_threshold_mean": float(self.sae.threshold.detach().float().mean().cpu().item()),
                "jumprelu_bandwidth": self.config.jumprelu_bandwidth,
            }
        )

    def _model_space_input(self, x: Tensor) -> Tensor:
        """Return the tensor that the SAE reconstructs for this run."""
        if uses_raw_activation_space(self.config.normalization_type):
            return x
        return self.normalizer.transform(x)

    def _build_train_metrics(
        self,
        *,
        loss: Tensor,
        reconstruction_loss: Tensor,
        auxk_loss: Tensor,
        sparsity_loss: Tensor,
        batch_mean_l0: Tensor,
        effective_sparsity_coefficient: float,
        x: Tensor,
        x_hat: Tensor,
        batch_metadata: dict[str, Any],
        update_seconds: float,
        stream_seconds: float,
        step_seconds: float,
    ) -> dict[str, Any]:
        reconstruction_metrics = compute_reconstruction_metrics(x_hat, x)
        dead = self.dead_tracker.summary(include_activation_frequency=False)
        token_count = int(x.shape[0])
        refill_seconds = float(batch_metadata.get("refill_seconds", 0.0))
        buffer_tokens = int(batch_metadata.get("buffer_tokens", 0) or 0)
        refill_chunks = batch_metadata.get("refill_chunk_metadata", [])
        if not isinstance(refill_chunks, list):
            refill_chunks = []
        producer_seconds = sum(
            float(chunk.get("producer_seconds", 0.0)) for chunk in refill_chunks if isinstance(chunk, dict)
        )
        generated_images = sum(
            int(chunk.get("images_generated", 0)) for chunk in refill_chunks if isinstance(chunk, dict)
        )
        generated_tokens = sum(
            int(chunk.get("activation_tokens_generated", 0)) for chunk in refill_chunks if isinstance(chunk, dict)
        )
        buffer_pack_seconds = max(refill_seconds - producer_seconds, 0.0)
        metrics: dict[str, Any] = {
            "step": self.state.steps_completed,
            "tokens_seen": self.state.tokens_seen,
            "loss": float(loss.cpu().item()),
            "train_mse": float(reconstruction_loss.cpu().item()),
            "explained_variance": reconstruction_metrics.explained_variance,
            "auxk_loss": float(auxk_loss.cpu().item()),
            "sparsity_loss": float(sparsity_loss.cpu().item()),
            "mean_l0": float(batch_mean_l0.cpu().item()),
            "sae_type": self.config.sae_type,
            "sparsity_coefficient": self.config.sparsity_coefficient,
            "effective_sparsity_coefficient": effective_sparsity_coefficient,
            "sparsity_warmup_steps": self.config.sparsity_warmup_steps,
            "dead_feature_count": dead.dead_count,
            "dead_feature_ratio": dead.dead_ratio,
            "learning_rate": self.config.lr,
            "top_k": self.config.top_k,
            "auxk_enabled": self.config.auxk_coef > 0,
            "sae_compute_dtype": self.config.compute_dtype,
            "optimizer_fused": self.config.optimizer_fused,
            "input_transform": self.normalizer.config.type,
            "input_center": self.normalizer.config.center,
            "activation_bias_norm": float(self.sae.activation_bias.detach().norm().cpu().item()),
            "sae_update_time": update_seconds,
            "stream_wait_time": stream_seconds,
            "end_to_end_step_time": step_seconds,
            "sae_tokens_per_second": token_count / max(update_seconds, 1e-12),
            "end_to_end_tokens_per_second": token_count / max(step_seconds, 1e-12),
            "buffer_refill_time": refill_seconds,
            "buffer_refill_happened": bool(batch_metadata.get("refill_happened", False)),
            "buffer_refill_tokens_per_second": (
                buffer_tokens / refill_seconds if buffer_tokens > 0 and refill_seconds > 0 else 0.0
            ),
            "buffer_capacity_bytes": int(batch_metadata.get("buffer_capacity_bytes", 0) or 0),
            "buffer_backlog_tokens": int(batch_metadata.get("buffer_backlog_tokens", 0) or 0),
            "buffer_backlog_bytes": int(batch_metadata.get("buffer_backlog_bytes", 0) or 0),
            "buffer_max_backlog_bytes": int(batch_metadata.get("buffer_max_backlog_bytes", 0) or 0),
            "buffer_producer_calls": int(batch_metadata.get("producer_calls", 0) or 0),
            "buffer_storage_dtype": batch_metadata.get("buffer_storage_dtype"),
            "dit_generation_time": producer_seconds,
            "dit_images_generated": generated_images,
            "dit_activation_tokens_generated": generated_tokens,
            "dit_images_per_second": generated_images / max(producer_seconds, 1e-12) if generated_images else 0.0,
            "dit_activation_tokens_per_second": (
                generated_tokens / max(producer_seconds, 1e-12) if generated_tokens else 0.0
            ),
            "buffer_pack_time": buffer_pack_seconds,
            "buffer_pack_gigabytes_per_second": (
                int(batch_metadata.get("buffer_capacity_bytes", 0) or 0) / max(buffer_pack_seconds, 1e-12) / 1e9
                if refill_seconds > 0
                else 0.0
            ),
        }
        metrics.update(self._device_memory_metrics())
        if isinstance(self.sae, JumpReLUSAE):
            threshold = self.sae.threshold.detach().float()
            metrics.update(
                {
                    "jumprelu_threshold_mean": float(threshold.mean().cpu().item()),
                    "jumprelu_threshold_min": float(threshold.min().cpu().item()),
                    "jumprelu_threshold_max": float(threshold.max().cpu().item()),
                }
            )
        metrics.update(self.input_statistics)
        return metrics

    def _effective_sparsity_coefficient(self) -> float:
        if self.config.sparsity_coefficient == 0:
            return 0.0
        if self.config.sparsity_warmup_steps == 0:
            return self.config.sparsity_coefficient
        next_step = self.state.steps_completed + 1
        scale = min(next_step / self.config.sparsity_warmup_steps, 1.0)
        return self.config.sparsity_coefficient * scale

    def _synchronize_device(self) -> None:
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(self.device)

    def _autocast_context(self) -> Any:
        if self.config.compute_dtype == "fp32":
            return nullcontext()
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)

    def _device_memory_metrics(self) -> dict[str, int]:
        if self.device.type != "cuda" or not torch.cuda.is_available():
            return {
                "device_memory_allocated_bytes": 0,
                "device_memory_reserved_bytes": 0,
                "device_peak_memory_allocated_bytes": 0,
                "device_peak_memory_reserved_bytes": 0,
            }
        return {
            "device_memory_allocated_bytes": int(torch.cuda.memory_allocated(self.device)),
            "device_memory_reserved_bytes": int(torch.cuda.memory_reserved(self.device)),
            "device_peak_memory_allocated_bytes": int(torch.cuda.max_memory_allocated(self.device)),
            "device_peak_memory_reserved_bytes": int(torch.cuda.max_memory_reserved(self.device)),
        }
