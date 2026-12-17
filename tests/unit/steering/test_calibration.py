"""R(t) calibration: accumulation, the measurement loop, the record format, schedule checks."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from torch import Tensor, nn

from dscope.hooks import HookSpec
from dscope.models import AdapterBatch
from dscope.steering.calibration import (
    RESIDUAL_RMS_RECORD_SCHEMA,
    CalibrationBatch,
    ResidualRmsAccumulator,
    calibrate_residual_rms,
    check_calibration_population,
    conditional_rows,
    load_residual_rms,
    relative_l2_rows,
    validate_relative_l2_schedule,
)
from dscope.steering.strength import build_batched_relative_l2_raw_direction_delta


@dataclass(frozen=True)
class Environment:
    environment_id: str
    inference: dict[str, Any]
    fixed_batch_size: int = 2
    uses_cfg: bool = False


def test_residual_rms_accumulator_keeps_steps_separate() -> None:
    accumulator = ResidualRmsAccumulator.create(2)
    accumulator.update(0, torch.tensor([[[3.0, 4.0], [0.0, 0.0]]]))
    accumulator.update(1, torch.tensor([[[0.0, 6.0], [0.0, 0.0]]]))

    assert accumulator.token_vectors == [2, 2]
    assert accumulator.scales() == pytest.approx([math.sqrt(12.5), math.sqrt(18.0)])


def test_residual_rms_accumulator_requires_every_step() -> None:
    accumulator = ResidualRmsAccumulator.create(2)
    accumulator.update(0, torch.ones(1, 2, 3))

    with pytest.raises(RuntimeError, match="every inference step"):
        accumulator.scales()


def test_load_residual_rms_requires_matching_environment(tmp_path: Path) -> None:
    environment = Environment(
        environment_id="sana_student",
        inference={"num_inference_steps": 2, "guidance_scale": 4.5},
        fixed_batch_size=8,
    )
    path = tmp_path / "rms.json"
    path.write_text(
        json.dumps(
            {
                "record_schema": RESIDUAL_RMS_RECORD_SCHEMA,
                "environment_id": "sana_student",
                "layer": 14,
                "hook_mode": "block_output",
                "hook_invocations_per_generation": 2,
                "inference": environment.inference,
                "residual_rms_l2_by_step": [10.0, 20.0],
            }
        )
    )

    assert load_residual_rms(path, environment=environment, layer=14, hook_mode="block_output") == [10.0, 20.0]
    with pytest.raises(ValueError, match="layer"):
        load_residual_rms(path, environment=environment, layer=13, hook_mode="block_output")


def test_conditional_rows_selects_the_conditional_cfg_half() -> None:
    value = torch.arange(4.0).reshape(4, 1, 1)

    assert conditional_rows(value, 2, True).flatten().tolist() == [2.0, 3.0]
    assert torch.equal(conditional_rows(value, 4, False), value)
    with pytest.raises(ValueError, match="captured batch is 4, expected 2"):
        conditional_rows(value, 2, False)


def test_validate_relative_l2_schedule_checks_length_and_sign() -> None:
    environment = Environment(environment_id="env", inference={"num_inference_steps": 2})

    assert validate_relative_l2_schedule(None, environment) is None
    assert validate_relative_l2_schedule([1, 2.5], environment) == (1.0, 2.5)
    with pytest.raises(ValueError, match="expected 2"):
        validate_relative_l2_schedule([1.0], environment)
    with pytest.raises(ValueError, match="finite and positive"):
        validate_relative_l2_schedule([1.0, 0.0], environment)


def test_relative_l2_rows_read_the_conditional_rows_under_cfg() -> None:
    environment = Environment(environment_id="env", inference={"num_inference_steps": 1}, uses_cfg=True)
    value = torch.ones(4, 3, 2)
    _, reports = build_batched_relative_l2_raw_direction_delta(
        value,
        direction=torch.ones(2),
        token_masks=torch.ones(4, 3, dtype=torch.bool),
        rho=torch.tensor([0.0, 0.0, 0.1, 0.2]),
        reference_l2=10.0,
    )

    rows = relative_l2_rows([reports], batch_size=2, environment=environment)

    assert [row["applied_rho"] for row in rows] == pytest.approx([0.1, 0.2])
    assert rows[0]["target_delta_l2_by_step"] == pytest.approx([1.0])
    assert rows[1]["relative_l2_error_max"] < 1e-6


# ---------------------------------------------------------------------------
# The measurement loop, on a fake adapter.
# ---------------------------------------------------------------------------


class _Scale(nn.Module):
    """Block ``i`` multiplies by ``i + 1``."""

    def __init__(self, factor: float) -> None:
        super().__init__()
        self.factor = factor

    def forward(self, x: Tensor) -> tuple[Tensor, None]:
        return x * self.factor, None


@dataclass
class _FakeAdapter:
    """Runs ``num_inference_steps`` passes of a two-block toy transformer on seeded noise."""

    tokens: int = 3
    hidden: int = 2
    uses_cfg: bool = False
    steps_run: int | None = None
    device: torch.device = field(default_factory=lambda: torch.device("cpu"))
    prompts_seen: list[list[str]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.transformer = nn.Module()
        self.transformer.transformer_blocks = nn.ModuleList([_Scale(1.0), _Scale(2.0)])
        self.pipeline = SimpleNamespace(scheduler=SimpleNamespace(timesteps=torch.tensor([999.0, 500.0, 0.0])))

    def visual_transformer(self) -> nn.Module:
        return self.transformer

    def resolve_visual_hook(self, layer: int, hook_mode: str) -> HookSpec:
        assert hook_mode == "block_output"
        return HookSpec(
            name=f"block_{layer}",
            module_path=f"transformer_blocks.{layer}",
            activation_type="visual_resid_post",
            io="output",
        )

    def generate_images(self, prompts: list[str], inference: dict[str, Any], **kwargs: Any) -> AdapterBatch:
        assert kwargs["output_type"] == "latent"
        generators = kwargs["generator"]
        assert len(generators) == len(prompts)
        self.prompts_seen.append(list(prompts))
        x = torch.stack([torch.randn(self.tokens, self.hidden, generator=g) for g in generators])
        if self.uses_cfg:
            x = torch.cat([x * 100.0, x])
        steps = int(inference["num_inference_steps"]) if self.steps_run is None else self.steps_run
        for step in range(steps):
            h = x * (step + 1)
            for block in self.transformer.transformer_blocks:
                h = block(h)[0]
        return AdapterBatch(value=x)


def _expected_rms(batches: list[CalibrationBatch], *, steps: int, adapter: _FakeAdapter, layer: int) -> list[float]:
    totals, counts = [0.0] * steps, [0] * steps
    for batch in batches:
        rows = [torch.Generator().manual_seed(seed) for seed in batch.seeds]
        x = torch.stack([torch.randn(adapter.tokens, adapter.hidden, generator=g) for g in rows])[: batch.real_count]
        for step in range(steps):
            # Block 0 multiplies by 1 and block 1 by 2, so block ``layer`` emits this.
            out = x * (step + 1) * (2.0 if layer == 1 else 1.0)
            totals[step] += float(out.float().square().sum())
            counts[step] += out.shape[0] * out.shape[1]
    return [math.sqrt(total / count) for total, count in zip(totals, counts, strict=True)]


@pytest.mark.parametrize("uses_cfg", [False, True])
def test_calibrate_residual_rms_measures_real_conditional_rows_per_step(tmp_path: Path, uses_cfg: bool) -> None:
    adapter = _FakeAdapter(uses_cfg=uses_cfg)
    environment = Environment(
        environment_id="toy_env",
        inference={"num_inference_steps": 2, "guidance_scale": 4.5},
        fixed_batch_size=2,
        uses_cfg=uses_cfg,
    )
    batches = [
        CalibrationBatch(prompts=["a", "b"], seeds=[0, 1], real_count=2),
        CalibrationBatch(prompts=["c", "c"], seeds=[2, 2], real_count=1),
    ]
    output = tmp_path / "calibration" / "toy_env.json"

    record = calibrate_residual_rms(
        adapter,  # type: ignore[arg-type]
        environment,
        batches,
        family="toy",
        layer=1,
        hook_mode="block_output",
        case_count=1,  # one case at each of three seeds: the three real rows
        seeds=[0, 1, 2],
        output_path=output,
    )

    assert adapter.prompts_seen == [["a", "b"], ["c", "c"]]
    assert record["record_schema"] == RESIDUAL_RMS_RECORD_SCHEMA
    assert record["token_vectors_by_step"] == [9, 9]
    assert record["batch_count"] == 2
    assert record["batch_size"] == 2
    assert record["hook_step_values"] == [999.0, 500.0]
    assert record["scheduler_terminal_values"] == [0.0]
    assert record["residual_rms_l2_by_step"] == pytest.approx(
        _expected_rms(batches, steps=2, adapter=adapter, layer=1), rel=1e-6
    )
    assert (record["case_count"], record["seeds"]) == (1, [0, 1, 2])
    assert json.loads(output.read_text(encoding="utf-8")) == record
    assert output.read_text(encoding="utf-8").endswith("}\n")
    loaded = load_residual_rms(output, environment=environment, layer=1, hook_mode="block_output")
    assert loaded == record["residual_rms_l2_by_step"]


@pytest.mark.parametrize(
    ("batches", "case_count", "seeds", "message"),
    [
        # Two cases at seed 0 are measured, the record would say three.
        ([CalibrationBatch(prompts=["a", "b"], seeds=[0, 0], real_count=2)], 3, [0], "describe 3 real rows per seed"),
        # The measured rows use seed 1, the record would say seed 0.
        ([CalibrationBatch(prompts=["a", "b"], seeds=[1, 1], real_count=2)], 2, [0], "per-seed counts {1: 2}"),
        # Padding rows are not measured: one real row of seed 0, not two.
        ([CalibrationBatch(prompts=["a", "a"], seeds=[0, 0], real_count=1)], 2, [0], "hold 1 real rows"),
        # Seeds listed twice.
        ([CalibrationBatch(prompts=["a", "b"], seeds=[0, 0], real_count=2)], 2, [0, 0], "non-empty and distinct"),
        # A batch whose size differs from the recorded batch_size.
        ([CalibrationBatch(prompts=["a", "b", "c"], seeds=[0, 0, 0], real_count=3)], 3, [0], "batch_size=2"),
        # Prompts and seeds that do not pair up.
        ([CalibrationBatch(prompts=["a", "b"], seeds=[0], real_count=1)], 1, [0], "2 prompts but 1 seeds"),
        ([CalibrationBatch(prompts=["a", "b"], seeds=[0, 0], real_count=3)], 3, [0], "real_count=3"),
        ([], 1, [0], "hold 0 real rows"),
    ],
)
def test_calibrate_residual_rms_rejects_metadata_that_disagrees_with_the_batches(
    tmp_path: Path, batches: list[CalibrationBatch], case_count: int, seeds: list[int], message: str
) -> None:
    adapter = _FakeAdapter()
    environment = Environment(environment_id="toy_env", inference={"num_inference_steps": 2})

    with pytest.raises(ValueError, match=re.escape(message)):
        calibrate_residual_rms(
            adapter,  # type: ignore[arg-type]
            environment,
            batches,
            family="toy",
            layer=0,
            hook_mode="block_output",
            case_count=case_count,
            seeds=seeds,
            output_path=tmp_path / "out.json",
        )
    assert adapter.prompts_seen == []  # checked before anything is generated
    assert not (tmp_path / "out.json").exists()


def test_calibration_population_accepts_the_benchmark_cases_times_seeds() -> None:
    batches = [
        CalibrationBatch(prompts=["a", "a", "b", "b"], seeds=[0, 1, 0, 1], real_count=4),
        CalibrationBatch(prompts=["c", "c", "c", "c"], seeds=[0, 1, 1, 1], real_count=2),
    ]

    check_calibration_population(batches, fixed_batch_size=4, case_count=3, seeds=[0, 1])


def test_calibrate_residual_rms_rejects_a_partial_schedule(tmp_path: Path) -> None:
    adapter = _FakeAdapter(steps_run=1)
    environment = Environment(environment_id="toy_env", inference={"num_inference_steps": 2})

    with pytest.raises(RuntimeError, match="ran 1 times, expected 2"):
        calibrate_residual_rms(
            adapter,  # type: ignore[arg-type]
            environment,
            [CalibrationBatch(prompts=["a", "b"], seeds=[0, 1], real_count=2)],
            family="toy",
            layer=0,
            hook_mode="block_output",
            case_count=1,
            seeds=[0, 1],
            output_path=tmp_path / "out.json",
        )
    assert not (tmp_path / "out.json").exists()
