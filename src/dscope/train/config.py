"""Resolved configuration contracts for shared-activation multi-SAE training."""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
from typing import Any, Literal, cast

from dscope.sae.base import SAEType
from dscope.sae.normalize import CenterEstimator, NormalizationType
from dscope.train.streams.double_buffer import BufferStorageDtype
from dscope.train.trainer import SAEComputeDtype

ActivationHookMode = Literal["block_output", "block_update"]
UnitSchedule = Literal["sequential", "parallel"]
NormalizationScope = Literal["shared", "per_unit"]

_HOOK_ALIASES: dict[str, ActivationHookMode] = {
    "output": "block_output",
    "block_output": "block_output",
    "update": "block_update",
    "block_update": "block_update",
}
_NORMALIZATION_TYPES = {
    "mean_scalar_norm",
    "mean_std",
    "rms",
    "mean_center",
    "layernorm_sqrt_d",
    "none",
}
_CENTER_ESTIMATORS = {"mean", "geometric_median"}
_SAE_TYPES = {"topk", "vanilla_l1", "jumprelu"}
_UNIT_KEYS = {"id", "activation", "normalization", "sae", "training", "checkpoint"}


def _require_mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise TypeError(f"{name} must be a mapping")
    return dict(value)


def _reject_unknown(mapping: dict[str, Any], allowed: set[str], name: str) -> None:
    unknown = sorted(set(mapping) - allowed)
    if unknown:
        raise ValueError(f"unknown {name} keys: {', '.join(unknown)}")


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(cast(dict[str, Any], merged[key]), value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def normalize_hook_mode(value: Any) -> ActivationHookMode:
    """Normalize concise output/update aliases to the canonical hook mode."""
    normalized = str(value).strip().lower()
    try:
        return _HOOK_ALIASES[normalized]
    except KeyError as exc:
        choices = ", ".join(sorted(_HOOK_ALIASES))
        raise ValueError(f"activation.hook must be one of: {choices}") from exc


@dataclass(frozen=True)
class ActivationRequest:
    """One model activation requested by an SAE unit."""

    layer: int
    hook: ActivationHookMode

    def __post_init__(self) -> None:
        if self.layer < 0:
            raise ValueError("activation.layer must be non-negative")

    @property
    def key(self) -> str:
        return f"layer_{self.layer:02d}:{self.hook}"

    @classmethod
    def from_mapping(cls, value: Any) -> ActivationRequest:
        mapping = _require_mapping(value, "activation")
        _reject_unknown(mapping, {"layer", "hook"}, "activation")
        if "layer" not in mapping or "hook" not in mapping:
            raise ValueError("activation requires layer and hook")
        return cls(layer=int(mapping["layer"]), hook=normalize_hook_mode(mapping["hook"]))


@dataclass(frozen=True)
class ActivationPipelineConfig:
    """Shared DiT activation generation and in-memory buffering settings."""

    prompt_batch_size: int = 8
    buffer_tokens: int = 65_536
    normalization_calibration_tokens: int = 65_536
    storage_dtype: BufferStorageDtype = "bf16"
    max_buffer_bytes: int | None = None
    shuffle: bool = True
    seed: int = 0
    unit_schedule: UnitSchedule = "sequential"
    normalization_scope: NormalizationScope = "shared"

    def __post_init__(self) -> None:
        if self.prompt_batch_size <= 0:
            raise ValueError("activation_pipeline.prompt_batch_size must be positive")
        if self.buffer_tokens <= 0:
            raise ValueError("activation_pipeline.buffer_tokens must be positive")
        if self.normalization_calibration_tokens <= 0:
            raise ValueError("activation_pipeline.normalization_calibration_tokens must be positive")
        if self.storage_dtype not in ("preserve", "bf16", "fp16", "fp32"):
            raise ValueError(f"unsupported activation_pipeline.storage_dtype: {self.storage_dtype}")
        if self.max_buffer_bytes is not None and self.max_buffer_bytes <= 0:
            raise ValueError("activation_pipeline.max_buffer_bytes must be positive")
        if self.unit_schedule not in ("sequential", "parallel"):
            raise ValueError(f"unsupported activation_pipeline.unit_schedule: {self.unit_schedule}")
        if self.normalization_scope not in ("shared", "per_unit"):
            raise ValueError(f"unsupported activation_pipeline.normalization_scope: {self.normalization_scope}")

    @classmethod
    def from_mapping(cls, value: Any) -> ActivationPipelineConfig:
        mapping = _require_mapping(value, "activation_pipeline")
        _reject_unknown(
            mapping,
            {
                "prompt_batch_size",
                "buffer_tokens",
                "normalization_calibration_tokens",
                "storage_dtype",
                "max_buffer_bytes",
                "shuffle",
                "seed",
                "unit_schedule",
                "normalization_scope",
            },
            "activation_pipeline",
        )
        return cls(
            prompt_batch_size=int(mapping.get("prompt_batch_size", 8)),
            buffer_tokens=int(mapping.get("buffer_tokens", 65_536)),
            normalization_calibration_tokens=int(
                mapping.get("normalization_calibration_tokens", mapping.get("buffer_tokens", 65_536))
            ),
            storage_dtype=cast(BufferStorageDtype, str(mapping.get("storage_dtype", "bf16"))),
            max_buffer_bytes=(None if mapping.get("max_buffer_bytes") is None else int(mapping["max_buffer_bytes"])),
            shuffle=bool(mapping.get("shuffle", True)),
            seed=int(mapping.get("seed", 0)),
            unit_schedule=cast(UnitSchedule, str(mapping.get("unit_schedule", "sequential"))),
            normalization_scope=cast(
                NormalizationScope,
                str(mapping.get("normalization_scope", "shared")),
            ),
        )


@dataclass(frozen=True)
class SharedValidationConfig:
    """Held-out shared activation generation and per-unit validation settings."""

    enabled: bool = False
    every_steps: int = 10_000
    token_count: int = 1_048_576
    batch_size_tokens: int = 4096
    prompt_batch_size: int = 8
    buffer_tokens: int = 65_536
    storage_dtype: BufferStorageDtype = "bf16"
    max_buffer_bytes: int | None = None

    def __post_init__(self) -> None:
        if self.every_steps <= 0:
            raise ValueError("validation.every_steps must be positive")
        if self.token_count <= 0 or self.batch_size_tokens <= 0:
            raise ValueError("validation token count and batch size must be positive")
        if self.prompt_batch_size <= 0 or self.buffer_tokens <= 0:
            raise ValueError("validation prompt batch and buffer size must be positive")
        if self.storage_dtype not in ("preserve", "bf16", "fp16", "fp32"):
            raise ValueError(f"unsupported validation.storage_dtype: {self.storage_dtype}")
        if self.max_buffer_bytes is not None and self.max_buffer_bytes <= 0:
            raise ValueError("validation.max_buffer_bytes must be positive")
        if self.buffer_tokens % self.batch_size_tokens:
            raise ValueError("validation.buffer_tokens must be divisible by validation.batch_size_tokens")

    @classmethod
    def from_mapping(cls, value: Any) -> SharedValidationConfig:
        mapping = _require_mapping(value, "validation")
        _reject_unknown(
            mapping,
            {
                "enabled",
                "every_steps",
                "token_count",
                "batch_size_tokens",
                "prompt_batch_size",
                "buffer_tokens",
                "storage_dtype",
                "max_buffer_bytes",
            },
            "validation",
        )
        return cls(
            enabled=bool(mapping.get("enabled", False)),
            every_steps=int(mapping.get("every_steps", 10_000)),
            token_count=int(mapping.get("token_count", 1_048_576)),
            batch_size_tokens=int(mapping.get("batch_size_tokens", 4096)),
            prompt_batch_size=int(mapping.get("prompt_batch_size", 8)),
            buffer_tokens=int(mapping.get("buffer_tokens", 65_536)),
            storage_dtype=cast(BufferStorageDtype, str(mapping.get("storage_dtype", "bf16"))),
            max_buffer_bytes=(None if mapping.get("max_buffer_bytes") is None else int(mapping["max_buffer_bytes"])),
        )


@dataclass(frozen=True)
class MultiSAELoggingConfig:
    """Downsampling cadence for local scalar files and W&B."""

    local_every_steps: int = 1
    wandb_every_steps: int = 100

    def __post_init__(self) -> None:
        if self.local_every_steps <= 0 or self.wandb_every_steps <= 0:
            raise ValueError("logging cadences must be positive")

    @classmethod
    def from_mapping(cls, value: Any) -> MultiSAELoggingConfig:
        mapping = _require_mapping(value, "logging")
        _reject_unknown(mapping, {"local_every_steps", "wandb_every_steps"}, "logging")
        return cls(
            local_every_steps=int(mapping.get("local_every_steps", 1)),
            wandb_every_steps=int(mapping.get("wandb_every_steps", 100)),
        )


@dataclass(frozen=True)
class SAEUnitSpec:
    """Fully resolved activation, normalization, SAE, and training unit."""

    id: str
    activation: ActivationRequest
    normalization: dict[str, Any]
    sae: dict[str, Any]
    training: dict[str, Any]
    checkpoint: dict[str, Any]

    @classmethod
    def from_mapping(cls, value: Any) -> SAEUnitSpec:
        mapping = _require_mapping(value, "SAE unit")
        _reject_unknown(mapping, _UNIT_KEYS, "SAE unit")
        unit_id = str(mapping.get("id", "")).strip()
        if not unit_id:
            raise ValueError("every SAE unit requires a non-empty id")
        activation = ActivationRequest.from_mapping(mapping.get("activation"))
        normalization = _validate_normalization(mapping.get("normalization", {}))
        sae = _validate_sae(mapping.get("sae", {}))
        training = _validate_training(mapping.get("training", {}))
        checkpoint = _validate_checkpoint(mapping.get("checkpoint", {}))
        return cls(
            id=unit_id,
            activation=activation,
            normalization=normalization,
            sae=sae,
            training=training,
            checkpoint=checkpoint,
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "activation": asdict(self.activation),
            "normalization": copy.deepcopy(self.normalization),
            "sae": copy.deepcopy(self.sae),
            "training": copy.deepcopy(self.training),
            "checkpoint": copy.deepcopy(self.checkpoint),
        }


def _validate_normalization(value: Any) -> dict[str, Any]:
    mapping = _require_mapping(value, "normalization")
    _reject_unknown(
        mapping,
        {"type", "center", "geometric_median_max_iter", "geometric_median_tol"},
        "normalization",
    )
    normalization_type = str(mapping.get("type", "none"))
    center = str(mapping.get("center", "mean"))
    if normalization_type not in _NORMALIZATION_TYPES:
        raise ValueError(f"unsupported normalization.type: {normalization_type}")
    if center not in _CENTER_ESTIMATORS:
        raise ValueError(f"unsupported normalization.center: {center}")
    max_iter = int(mapping.get("geometric_median_max_iter", 128))
    tolerance = float(mapping.get("geometric_median_tol", 1e-5))
    if max_iter <= 0 or tolerance <= 0:
        raise ValueError("geometric median iteration and tolerance settings must be positive")
    return {
        "type": cast(NormalizationType, normalization_type),
        "center": cast(CenterEstimator, center),
        "geometric_median_max_iter": max_iter,
        "geometric_median_tol": tolerance,
    }


def _validate_sae(value: Any) -> dict[str, Any]:
    mapping = _require_mapping(value, "sae")
    _reject_unknown(
        mapping,
        {
            "type",
            "expansion_factor",
            "top_k",
            "auxk_coef",
            "sparsity_coefficient",
            "jumprelu_initial_threshold",
            "jumprelu_bandwidth",
            "jumprelu_initial_l0",
            "jumprelu_threshold_calibration_tokens",
            "examples_until_dead",
            "decoder_unit_norm",
        },
        "sae",
    )
    sae_type = str(mapping.get("type", "topk"))
    if sae_type not in _SAE_TYPES:
        raise ValueError(f"unsupported sae.type: {sae_type}")
    result: dict[str, Any] = {
        "type": cast(SAEType, sae_type),
        "expansion_factor": int(mapping.get("expansion_factor", 16)),
        "top_k": int(mapping.get("top_k", 64)),
        "auxk_coef": float(mapping.get("auxk_coef", 1.0 / 32.0 if sae_type == "topk" else 0.0)),
        "sparsity_coefficient": float(mapping.get("sparsity_coefficient", 0.0)),
        "jumprelu_initial_threshold": float(mapping.get("jumprelu_initial_threshold", 1e-3)),
        "jumprelu_bandwidth": float(mapping.get("jumprelu_bandwidth", 1e-3)),
        "jumprelu_initial_l0": (
            None if mapping.get("jumprelu_initial_l0") is None else int(mapping["jumprelu_initial_l0"])
        ),
        "jumprelu_threshold_calibration_tokens": int(mapping.get("jumprelu_threshold_calibration_tokens", 4096)),
        "examples_until_dead": int(mapping.get("examples_until_dead", 256_000)),
        "decoder_unit_norm": bool(mapping.get("decoder_unit_norm", True)),
    }
    if result["expansion_factor"] <= 0 or result["top_k"] <= 0 or result["examples_until_dead"] <= 0:
        raise ValueError("SAE expansion, top_k, and dead-feature window must be positive")
    if result["auxk_coef"] < 0:
        raise ValueError("sae.auxk_coef cannot be negative")
    if result["sparsity_coefficient"] < 0:
        raise ValueError("sae.sparsity_coefficient cannot be negative")
    if result["jumprelu_initial_threshold"] <= 0 or result["jumprelu_bandwidth"] <= 0:
        raise ValueError("JumpReLU threshold and bandwidth must be positive")
    if result["jumprelu_initial_l0"] is not None and result["jumprelu_initial_l0"] <= 0:
        raise ValueError("sae.jumprelu_initial_l0 must be positive")
    if result["jumprelu_threshold_calibration_tokens"] <= 0:
        raise ValueError("sae.jumprelu_threshold_calibration_tokens must be positive")
    if sae_type != "topk" and result["auxk_coef"] != 0:
        raise ValueError("sae.auxk_coef is supported only for TopK")
    if sae_type == "topk" and result["sparsity_coefficient"] != 0:
        raise ValueError("TopK cannot set sae.sparsity_coefficient")
    return result


def _validate_training(value: Any) -> dict[str, Any]:
    mapping = _require_mapping(value, "training")
    _reject_unknown(
        mapping,
        {
            "steps",
            "batch_size_tokens",
            "lr",
            "seed",
            "compute_dtype",
            "optimizer_fused",
            "sparsity_warmup_steps",
        },
        "training",
    )
    compute_dtype = str(mapping.get("compute_dtype", "fp32"))
    if compute_dtype not in {"fp32", "bf16"}:
        raise ValueError(f"unsupported training.compute_dtype: {compute_dtype}")
    steps = int(mapping.get("steps", 100_000))
    batch_size_tokens = int(mapping.get("batch_size_tokens", 4096))
    learning_rate = float(mapping.get("lr", 1e-4))
    if steps <= 0 or batch_size_tokens <= 0 or learning_rate <= 0:
        raise ValueError("training steps, batch size, and learning rate must be positive")
    sparsity_warmup_steps = int(mapping.get("sparsity_warmup_steps", 10_000))
    if sparsity_warmup_steps < 0:
        raise ValueError("training.sparsity_warmup_steps cannot be negative")
    result = {
        "steps": steps,
        "batch_size_tokens": batch_size_tokens,
        "lr": learning_rate,
        "seed": int(mapping.get("seed", 0)),
        "compute_dtype": cast(SAEComputeDtype, compute_dtype),
        "optimizer_fused": bool(mapping.get("optimizer_fused", False)),
        "sparsity_warmup_steps": sparsity_warmup_steps,
    }
    return result


def _validate_checkpoint(value: Any) -> dict[str, Any]:
    mapping = _require_mapping(value, "checkpoint")
    _reject_unknown(
        mapping,
        {"every_steps", "keep_optimizer", "best_keep_optimizer", "save_final", "save_best"},
        "checkpoint",
    )
    every_steps = int(mapping.get("every_steps", 0))
    if every_steps < 0:
        raise ValueError("checkpoint.every_steps cannot be negative")
    return {
        "every_steps": every_steps,
        "keep_optimizer": bool(mapping.get("keep_optimizer", True)),
        "best_keep_optimizer": bool(mapping.get("best_keep_optimizer", False)),
        "save_final": bool(mapping.get("save_final", True)),
        "save_best": bool(mapping.get("save_best", True)),
    }


@dataclass(frozen=True)
class MultiSAEPlan:
    """One shared activation pipeline and its resolved SAE units."""

    pipeline: ActivationPipelineConfig
    validation: SharedValidationConfig
    logging: MultiSAELoggingConfig
    units: tuple[SAEUnitSpec, ...]

    def __post_init__(self) -> None:
        if not self.units:
            raise ValueError("sae_units cannot be empty")
        ids = [unit.id for unit in self.units]
        if len(ids) != len(set(ids)):
            raise ValueError("SAE unit ids must be unique")
        batch_sizes = {int(unit.training["batch_size_tokens"]) for unit in self.units}
        steps = {int(unit.training["steps"]) for unit in self.units}
        if len(batch_sizes) != 1 or len(steps) != 1:
            raise ValueError("units in one shared job must use the same training steps and token batch size")
        batch_size = next(iter(batch_sizes))
        if self.pipeline.buffer_tokens % batch_size:
            raise ValueError("activation_pipeline.buffer_tokens must be divisible by unit training batch size")

    @property
    def steps(self) -> int:
        return int(self.units[0].training["steps"])

    @property
    def batch_size_tokens(self) -> int:
        return int(self.units[0].training["batch_size_tokens"])

    @property
    def activation_requests(self) -> tuple[ActivationRequest, ...]:
        unique = {unit.activation.key: unit.activation for unit in self.units}
        return tuple(unique[key] for key in sorted(unique))

    def as_dict(self) -> dict[str, Any]:
        return {
            "activation_pipeline": asdict(self.pipeline),
            "validation": asdict(self.validation),
            "logging": asdict(self.logging),
            "sae_units": [unit.as_dict() for unit in self.units],
        }


def resolve_multi_sae_plan(config: dict[str, Any]) -> MultiSAEPlan:
    """Resolve defaults and validate a shared-activation multi-SAE config."""
    if "activation_pipeline" not in config:
        raise ValueError("multi-SAE config requires activation_pipeline")
    pipeline = ActivationPipelineConfig.from_mapping(config["activation_pipeline"])
    validation = SharedValidationConfig.from_mapping(config.get("validation", {}))
    logging = MultiSAELoggingConfig.from_mapping(config.get("logging", {}))
    defaults = _require_mapping(config.get("sae_unit_defaults", {}), "sae_unit_defaults")
    _reject_unknown(defaults, _UNIT_KEYS - {"id"}, "sae_unit_defaults")
    raw_units = config.get("sae_units")
    if not isinstance(raw_units, list) or not raw_units:
        raise ValueError("multi-SAE config requires a non-empty sae_units list")
    units = tuple(
        SAEUnitSpec.from_mapping(_deep_merge(defaults, _require_mapping(raw_unit, "SAE unit")))
        for raw_unit in raw_units
    )
    return MultiSAEPlan(pipeline=pipeline, validation=validation, logging=logging, units=units)
