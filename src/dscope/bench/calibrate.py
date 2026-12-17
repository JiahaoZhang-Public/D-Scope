"""R(t) calibration for the benchmark: the per-step residual RMS of unsteered source generations.

The measurement and the record format are ``dscope.steering.calibration``;
this module supplies the benchmark population. The paper run calibrates each
environment on the 200 development source prompts at seed 0 (no target prompts,
no masks), generated in the environment's fixed-shape batches with padding rows
excluded from the statistics.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from dscope.bench.cases import case_seed_rows, fixed_batches
from dscope.bench.environments import load_adapter
from dscope.bench.schema import BenchmarkCase
from dscope.models.environment import ModelEnvironment
from dscope.steering.calibration import CalibrationBatch, calibrate_residual_rms

__all__ = ["calibrate_benchmark_residual_rms"]


def calibrate_benchmark_residual_rms(
    environment: ModelEnvironment,
    cases: Sequence[BenchmarkCase],
    *,
    seeds: Sequence[int],
    layer: int,
    hook_mode: str,
    family: str,
    output_path: str | Path,
) -> dict[str, Any]:
    """Measure ``R(t)`` on the source prompts of ``cases`` x ``seeds`` and write the calibration record."""
    seeds = [int(value) for value in seeds]
    adapter = load_adapter(environment)
    rows = case_seed_rows(cases, seeds)
    batches = (
        CalibrationBatch(
            prompts=[row.case.source_prompt for row in batch],
            seeds=[row.seed for row in batch],
            real_count=sum(not row.padding for row in batch),
        )
        for batch in fixed_batches(rows, environment.fixed_batch_size)
    )
    return calibrate_residual_rms(
        adapter,
        environment,
        batches,
        family=family,
        layer=layer,
        hook_mode=hook_mode,
        case_count=len(cases),
        seeds=seeds,
        output_path=output_path,
    )
