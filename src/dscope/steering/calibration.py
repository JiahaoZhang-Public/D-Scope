"""R(t) calibration: the per-step reference residual scale of relative-L2 steering (paper Sec. 3.3).

``R(t) = sqrt(sum ||h||_2^2 / N_t)`` over every raw token vector ``h`` that the
hooked block emits at denoising step ``t``, pooled over unsteered generations
of the calibration prompts. Only the conditional half of a classifier-free
guidance batch and only real (non-padding) rows are counted.

:func:`calibrate_residual_rms` measures ``R(t)`` with a loaded adapter and
writes the calibration record; :func:`load_residual_rms` reads a record back
and checks that it matches the generation environment it is used with. The
caller (the benchmark layer) supplies the environment, the loaded adapter and
the fixed-shape prompt batches.

Record format (JSON, ``record_schema`` below): ``environment_id``, ``layer``,
``hook_mode``, ``inference`` and ``hook_invocations_per_generation`` identify
the generation schedule; ``residual_rms_l2_by_step`` holds ``R(t)`` for each
step, alongside the raw sums it was computed from.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import torch
from torch import Tensor, nn

from dscope.hooks.resolver import resolve_module_path
from dscope.models import VisualModelAdapter
from dscope.steering.strength import RelativeL2ScaleReport

__all__ = [
    "RESIDUAL_RMS_RECORD_SCHEMA",
    "CalibrationBatch",
    "GenerationEnvironment",
    "ResidualRmsAccumulator",
    "calibrate_residual_rms",
    "check_calibration_population",
    "conditional_rows",
    "load_residual_rms",
    "relative_l2_rows",
    "seeded_generators",
    "validate_relative_l2_schedule",
]

# Part of the stored file format: kept verbatim so that calibration records
# written by the implementation behind the paper results still load.
RESIDUAL_RMS_RECORD_SCHEMA = "e303-run1-residual-rms.v1"


class GenerationEnvironment(Protocol):
    """The parts of a revision-locked generation environment that calibration reads.

    ``dscope.bench`` defines the concrete environment; any object with these
    attributes works.
    """

    @property
    def environment_id(self) -> str:
        """Stable environment identifier recorded in the calibration record."""

    @property
    def inference(self) -> Mapping[str, Any]:
        """Inference schedule passed to the adapter; must include ``num_inference_steps``."""

    @property
    def fixed_batch_size(self) -> int:
        """Generation batch size, padding rows included."""

    @property
    def uses_cfg(self) -> bool:
        """Whether the hooked activations stack an unconditional and a conditional half."""


@dataclass(frozen=True)
class CalibrationBatch:
    """One fixed-shape generation batch.

    ``prompts`` and ``seeds`` are parallel and include padding rows; the first
    ``real_count`` rows are real and only those are measured.
    """

    prompts: Sequence[str]
    seeds: Sequence[int]
    real_count: int


@dataclass
class ResidualRmsAccumulator:
    """Accumulate raw token-vector squared norms independently by step."""

    squared_l2_sum: list[float]
    token_vectors: list[int]

    @classmethod
    def create(cls, steps: int) -> ResidualRmsAccumulator:
        if steps <= 0:
            raise ValueError("steps must be positive")
        return cls([0.0] * steps, [0] * steps)

    def update(self, step: int, value: Tensor) -> None:
        if value.ndim != 3:
            raise ValueError("calibration activations must be [batch, tokens, hidden]")
        if not 0 <= step < len(self.squared_l2_sum):
            raise IndexError(f"step {step} is outside the calibration schedule")
        self.squared_l2_sum[step] += float(value.float().square().sum())
        self.token_vectors[step] += int(value.shape[0] * value.shape[1])

    def scales(self) -> list[float]:
        if any(count <= 0 for count in self.token_vectors):
            raise RuntimeError("every inference step requires calibration activations")
        return [math.sqrt(total / count) for total, count in zip(self.squared_l2_sum, self.token_vectors, strict=True)]


def conditional_rows(value: Tensor, batch_size: int, uses_cfg: bool) -> Tensor:
    """Return the conditional rows of a hooked batch (the second half under classifier-free guidance)."""
    expected = batch_size * (2 if uses_cfg else 1)
    if value.shape[0] != expected:
        raise ValueError(f"captured batch is {value.shape[0]}, expected {expected}")
    return value[-batch_size:] if uses_cfg else value


def seeded_generators(device: torch.device, seeds: Sequence[int]) -> list[torch.Generator]:
    """One ``torch.Generator`` per row on ``device``, seeded with the row's seed."""
    generators = []
    for seed in seeds:
        generator = torch.Generator(device=device.type)
        generator.manual_seed(int(seed))
        generators.append(generator)
    return generators


def _tensor_output(output: object, index: int | None) -> Tensor:
    if isinstance(output, Tensor):
        if index is not None:
            raise ValueError("hook index cannot select from a tensor output")
        return output
    if isinstance(output, tuple | list):
        selected = index
        if selected is None:
            selected = next((position for position, item in enumerate(output) if isinstance(item, Tensor)), None)
        item = output[selected] if selected is not None else None
        if isinstance(item, Tensor):
            return item
    raise TypeError(f"unsupported hook output type: {type(output).__name__}")


def _scheduler_timesteps(adapter: Any) -> list[float]:
    pipeline = getattr(adapter, "pipeline", None)
    scheduler = getattr(pipeline, "scheduler", None)
    timesteps = getattr(scheduler, "timesteps", None)
    if isinstance(timesteps, Tensor):
        return [float(value) for value in timesteps.detach().cpu().flatten()]
    if timesteps is None:
        return []
    return [float(value) for value in timesteps]


def check_calibration_population(
    batches: Sequence[CalibrationBatch],
    *,
    fixed_batch_size: int,
    case_count: int,
    seeds: Sequence[int],
) -> None:
    """Raise unless ``batches`` hold what a calibration record states about them.

    The record stores ``case_count``, ``seeds`` and ``batch_size`` next to the
    measurement. The real rows of the batches must be ``case_count`` rows for
    each of the distinct ``seeds`` (the cases x seeds population of the
    benchmark), and every batch must have ``fixed_batch_size`` rows with one
    seed per prompt.
    """
    if case_count <= 0:
        raise ValueError("calibration case_count must be positive")
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError(f"calibration seeds must be non-empty and distinct, got {list(seeds)}")
    counts: Counter[int] = Counter()
    for index, batch in enumerate(batches):
        size = len(batch.prompts)
        if len(batch.seeds) != size:
            raise ValueError(f"calibration batch {index} has {size} prompts but {len(batch.seeds)} seeds")
        if size != fixed_batch_size:
            raise ValueError(
                f"calibration batch {index} has {size} rows; the record states batch_size={fixed_batch_size}"
            )
        if not 0 <= batch.real_count <= size:
            raise ValueError(f"calibration batch {index} has real_count={batch.real_count} for {size} rows")
        counts.update(int(seed) for seed in batch.seeds[: batch.real_count])
    expected = {int(seed): int(case_count) for seed in seeds}
    if dict(counts) != expected:
        measured = {seed: counts[seed] for seed in sorted(counts)}
        raise ValueError(
            f"calibration record metadata does not match the measured rows: case_count={case_count} and "
            f"seeds={list(seeds)} describe {case_count} real rows per seed, but the batches hold "
            f"{sum(counts.values())} real rows with per-seed counts {measured}"
        )


@torch.inference_mode()
def calibrate_residual_rms(
    adapter: VisualModelAdapter,
    environment: GenerationEnvironment,
    batches: Iterable[CalibrationBatch],
    *,
    family: str,
    layer: int,
    hook_mode: str,
    case_count: int,
    seeds: Sequence[int],
    output_path: str | Path,
) -> dict[str, Any]:
    """Estimate one raw residual token-L2 RMS scalar per inference step and write the record.

    ``adapter`` must already be loaded with the environment's model config.
    Each batch is generated unsteered (``output_type="latent"``) with one
    seeded generator per row while a forward hook on the ``(layer,
    hook_mode)`` block accumulates the conditional, real rows of every step.
    ``case_count`` and ``seeds`` are recorded as metadata; before anything is
    generated, :func:`check_calibration_population` verifies that they (and
    the environment's batch size) describe ``batches``.
    """
    seeds = [int(value) for value in seeds]
    batch_list = list(batches)
    check_calibration_population(
        batch_list,
        fixed_batch_size=int(environment.fixed_batch_size),
        case_count=int(case_count),
        seeds=seeds,
    )
    expected_steps = int(environment.inference["num_inference_steps"])
    accumulator = ResidualRmsAccumulator.create(expected_steps)
    spec = adapter.resolve_visual_hook(int(layer), str(hook_mode))
    module = resolve_module_path(adapter.visual_transformer(), spec.module_path)
    scheduler_timesteps: list[float] = []
    batch_count = 0
    for batch in batch_list:
        real_count = int(batch.real_count)
        batch_size = len(batch.prompts)
        invocation = 0

        def hook(
            _module: nn.Module,
            _inputs: tuple[object, ...],
            output: object,
            batch_size: int = batch_size,
            real_count: int = real_count,
        ) -> None:
            nonlocal invocation
            if invocation >= expected_steps:
                raise RuntimeError("calibration hook ran more often than the inference schedule")
            value = conditional_rows(_tensor_output(output, spec.index), batch_size, environment.uses_cfg)
            accumulator.update(invocation, value[:real_count])
            invocation += 1

        handle = module.register_forward_hook(hook)
        try:
            generation_result = adapter.generate_images(
                list(batch.prompts),
                environment.inference,
                generator=seeded_generators(adapter.device, batch.seeds),
                output_type="latent",
            )
            del generation_result
        finally:
            handle.remove()
        if invocation != expected_steps:
            raise RuntimeError(f"calibration hook ran {invocation} times, expected {expected_steps}")
        if not scheduler_timesteps:
            scheduler_timesteps = _scheduler_timesteps(adapter)
        batch_count += 1

    result: dict[str, Any] = {
        "record_schema": RESIDUAL_RMS_RECORD_SCHEMA,
        "family": family,
        "environment_id": environment.environment_id,
        "layer": int(layer),
        "hook_mode": str(hook_mode),
        "case_count": case_count,
        "seeds": seeds,
        "batch_size": environment.fixed_batch_size,
        "batch_count": batch_count,
        "inference": environment.inference,
        "scheduler_timesteps": scheduler_timesteps,
        "hook_step_values": scheduler_timesteps[:expected_steps],
        "scheduler_terminal_values": scheduler_timesteps[expected_steps:],
        "hook_invocations_per_generation": expected_steps,
        "squared_l2_sum_by_step": accumulator.squared_l2_sum,
        "token_vectors_by_step": accumulator.token_vectors,
        "residual_rms_l2_by_step": accumulator.scales(),
        "uses_target_prompts": False,
        "uses_region_masks": False,
    }
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def load_residual_rms(
    path: str | Path,
    *,
    environment: GenerationEnvironment,
    layer: int,
    hook_mode: str,
) -> list[float]:
    """Load a calibration only when it matches the generation environment."""
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict) or value.get("record_schema") != RESIDUAL_RMS_RECORD_SCHEMA:
        raise ValueError("unsupported residual-RMS calibration record")
    expected = {
        "environment_id": environment.environment_id,
        "layer": int(layer),
        "hook_mode": str(hook_mode),
        "hook_invocations_per_generation": int(environment.inference["num_inference_steps"]),
    }
    for key, expected_value in expected.items():
        if value.get(key) != expected_value:
            raise ValueError(f"residual-RMS calibration {key} does not match generation")
    recorded_inference = value.get("inference")
    if not isinstance(recorded_inference, dict) or recorded_inference != environment.inference:
        raise ValueError("residual-RMS calibration inference schedule does not match generation")
    scales = [float(item) for item in value.get("residual_rms_l2_by_step", [])]
    if len(scales) != int(environment.inference["num_inference_steps"]):
        raise ValueError("residual-RMS calibration has the wrong number of steps")
    if any(not math.isfinite(item) or item <= 0 for item in scales):
        raise ValueError("residual-RMS values must be finite and positive")
    return scales


def validate_relative_l2_schedule(
    values: Sequence[float] | None,
    environment: GenerationEnvironment,
) -> tuple[float, ...] | None:
    """Return ``R(t)`` as a tuple after checking it has one finite, positive value per inference step."""
    if values is None:
        return None
    schedule = tuple(float(value) for value in values)
    expected = int(environment.inference["num_inference_steps"])
    if len(schedule) != expected:
        raise ValueError(f"relative-L2 schedule has {len(schedule)} values, expected {expected}")
    if any(not np.isfinite(value) or value <= 0 for value in schedule):
        raise ValueError("relative-L2 reference values must be finite and positive")
    return schedule


def relative_l2_rows(
    reports: Sequence[Sequence[RelativeL2ScaleReport]],
    *,
    batch_size: int,
    environment: GenerationEnvironment,
) -> list[dict[str, Any]]:
    """Summarize per-step relative-L2 reports for each conditional row of a steered batch."""
    offset = batch_size if environment.uses_cfg else 0
    summaries: list[dict[str, Any]] = []
    for row_index in range(batch_size):
        row_reports = [step[offset + row_index] for step in reports]
        target = [report.target_delta_l2 for report in row_reports]
        actual = [report.final_delta_l2_mean for report in row_reports]
        errors = [
            abs(observed - expected) / expected
            for observed, expected in zip(actual, target, strict=True)
            if expected > 0
        ]
        summaries.append(
            {
                "applied_rho": row_reports[0].rho,
                "reference_l2_by_step": [report.reference_l2 for report in row_reports],
                "target_delta_l2_by_step": target,
                "actual_delta_l2_by_step": actual,
                "relative_l2_error_max": max(errors) if errors else 0.0,
            }
        )
    return summaries
