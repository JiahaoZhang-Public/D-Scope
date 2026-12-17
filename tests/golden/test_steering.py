"""Golden equivalence of ``dscope.steering`` with the legacy steering layer (group ``steering/``).

Each case feeds ``case.inputs()`` to the ported code the way the generator fed
them to the legacy code, and compares with ``golden.check``. ``ToyTransformer``
is the generator's fake, re-implemented verbatim from the golden README.

Float32 kernels are not bit-reproducible across CPU architectures and torch
builds, so on a machine other than the fixture's the float32 cases agree to
their ``allclose`` specs rather than bitwise.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
import torch
from golden_support import GoldenCase, GoldenStore
from PIL import Image
from torch import Tensor, nn

from dscope.hooks import HookSpec
from dscope.sae import ActivationNormalizer, NormalizerConfig, build_sae
from dscope.sae.factory import SAEModel
from dscope.sae.normalize import uses_raw_activation_space
from dscope.steering.calibration import (
    ResidualRmsAccumulator,
    conditional_rows,
    load_residual_rms,
    relative_l2_rows,
    validate_relative_l2_schedule,
)
from dscope.steering.direction import decoder_direction_in_raw_space
from dscope.steering.hooks import (
    HookInvocationCounter,
    apply_decoder_direction_to_tensor,
    apply_token_delta_to_channel_first_tensor,
    apply_token_delta_to_tensor,
    channel_first_to_token_last,
    edit_hook_output_with_token_delta,
    register_hook_invocation_counter,
    register_token_delta_hook,
    register_transport_direction_hook,
    steer_hook_output_with_mask,
    token_last_to_channel_first,
)
from dscope.steering.latent import (
    apply_gated_latent_scaling_to_tensor,
    apply_latent_ablation_to_tensor,
    pixel_mask_to_token_mask,
    register_gated_latent_scaling_hook,
)
from dscope.steering.masks import mask_image_to_token_mask, resolve_token_grid
from dscope.steering.strength import (
    build_batched_relative_l2_decoder_delta,
    build_batched_relative_l2_raw_direction_delta,
    register_relative_l2_decoder_direction_hook,
    register_relative_l2_raw_direction_hook,
    residual_token_l2_rms,
)

FIXTURES = Path(__file__).resolve().parent / "fixtures"
HIDDEN = 32
EXPECTED_CASE_COUNT = 26
TENSORS = "outputs.safetensors"
TABLES = "outputs.json"
CALIBRATION_ACTIVATIONS_CASE = "steering/hooks/relative_l2_tensor_output"

# Normalization id -> (NormalizerConfig type, center), as the generator names them.
NORMALIZATIONS: Mapping[str, tuple[str, str]] = {
    "none": ("none", "mean"),
    "rms": ("rms", "mean"),
    "layernorm_sqrt_d": ("layernorm_sqrt_d", "mean"),
    "mean_center_mean": ("mean_center", "mean"),
    "mean_center_geometric_median": ("mean_center", "geometric_median"),
}


def _steering_ids() -> list[str]:
    manifest = FIXTURES / "MANIFEST.json"
    if not manifest.exists():
        return []
    cases = json.loads(manifest.read_text(encoding="utf-8"))["cases"]
    return sorted(str(case["id"]) for case in cases if str(case["id"]).startswith("steering/"))


# ---------------------------------------------------------------------------
# Generator fakes and shared toy recipes (golden README).
# ---------------------------------------------------------------------------


class ToyBlock(nn.Module):
    def __init__(self, hidden: int, *, tuple_output: bool = False) -> None:
        super().__init__()
        self.proj = nn.Linear(hidden, hidden)
        self.tuple_output = tuple_output

    def forward(self, x: Tensor) -> Any:
        y = x + torch.tanh(self.proj(x))
        return (y, None) if self.tuple_output else y


class ToyTransformer(nn.Module):
    def __init__(self, hidden: int, *, tuple_block: bool = False) -> None:
        super().__init__()
        self.transformer_blocks = nn.ModuleList(
            [ToyBlock(hidden), ToyBlock(hidden, tuple_output=tuple_block), ToyBlock(hidden)]
        )

    def forward(self, x: Tensor) -> Tensor:
        for block in self.transformer_blocks:
            out = block(x)
            x = out[0] if isinstance(out, tuple) else out
        return x


def _prefixed(inputs: Mapping[str, Tensor], prefix: str) -> dict[str, Tensor]:
    return {key[len(prefix) :]: value for key, value in inputs.items() if key.startswith(prefix)}


def _toy(inputs: Mapping[str, Tensor], *, tuple_block: bool = False) -> ToyTransformer:
    model = ToyTransformer(HIDDEN, tuple_block=tuple_block).float()
    model.load_state_dict(_prefixed(inputs, "toy."))
    model.train(False)
    return model


def _fit_normalizer(norm_id: str, x_cal: Tensor) -> ActivationNormalizer:
    norm_type, center = NORMALIZATIONS[norm_id]
    normalizer = ActivationNormalizer(NormalizerConfig(type=norm_type, center=center))  # type: ignore[arg-type]
    normalizer.fit(x_cal.float())
    return normalizer


def _normalizer_from_inputs(golden: GoldenStore, norm_id: str, inputs: Mapping[str, Tensor]) -> ActivationNormalizer:
    """Restore the stored ``normalizer.*`` tensors; the non-tensor state comes from a refit.

    Every toy normalizer was fit on ``dit_like_activations(256, 32, seed=100)``,
    which the hooks cases store as ``x_cal``; the refit uses those stored bits.
    """
    x_cal = golden.case(CALIBRATION_ACTIVATIONS_CASE).inputs()["x_cal"]
    fitted = _fit_normalizer(norm_id, x_cal)
    stored = _prefixed(inputs, "normalizer.")
    for key, value in stored.items():
        torch.testing.assert_close(getattr(fitted, key), value, atol=1e-5, rtol=1e-5, msg=f"refit {key}")
    state = {**fitted.state_dict(), **stored}
    return ActivationNormalizer.from_state_dict(state)


def _normalizer_scalars(normalizer: ActivationNormalizer) -> dict[str, Any]:
    return {key: value for key, value in normalizer.state_dict().items() if not isinstance(value, Tensor)}


def _sae_from_inputs(family: str, inputs: Mapping[str, Tensor]) -> SAEModel:
    sae = build_sae(
        sae_type=family,  # type: ignore[arg-type]
        input_dim=HIDDEN,
        expansion_factor=4,
        decoder_unit_norm=True,
        top_k=8,
        jumprelu_initial_threshold=1e-3,
        jumprelu_bandwidth=1e-3,
        jumprelu_initial_l0=12 if family == "jumprelu" else None,
    )
    sae.load_state_dict(_prefixed(inputs, "sae."))
    return sae


def _reports(steps: Any) -> list[list[dict[str, Any]]]:
    return [[report.to_dict() for report in step] for step in steps]


def _block_spec(name: str) -> HookSpec:
    return HookSpec(name=name, module_path="transformer_blocks.1", activation_type="visual_resid_post", io="output")


# ---------------------------------------------------------------------------
# Case runners.
# ---------------------------------------------------------------------------


def _strength(golden: GoldenStore, case: GoldenCase, _tmp: Path) -> None:
    inputs = case.inputs()
    value, masks = inputs["value"], inputs["token_masks"]
    outputs: dict[str, Tensor] = {"rms.value": residual_token_l2_rms(value)}
    reports: dict[str, Any] = {}
    variants: dict[str, tuple[Tensor, float | Tensor, float | Tensor]] = {
        "shared__rho_float": (inputs["shared"], 0.3, 50.0),
        "per_row__rho_tensor": (inputs["per_row"], torch.tensor([0.15, 0.0, 0.5]), torch.tensor([40.0, 41.0, 42.0])),
        "per_token__rho_scalar_tensor": (inputs["per_token"], torch.tensor(0.25), 45.0),
    }
    assert set(variants) == set(case.params["variants"])
    for name, (direction, rho, reference) in variants.items():
        delta, row_reports = build_batched_relative_l2_raw_direction_delta(
            value, direction=direction, token_masks=masks, rho=rho, reference_l2=reference, scale_label="dense_raw"
        )
        outputs[f"{name}.delta"] = delta
        reports[name] = [report.to_dict() for report in row_reports]
    delta, row_reports = build_batched_relative_l2_raw_direction_delta(
        value, direction=inputs["shared"], token_masks=masks[0], rho=0.2, reference_l2=30.0
    )
    outputs["shared_1d_mask.delta"] = delta
    reports["shared_1d_mask"] = [report.to_dict() for report in row_reports]
    golden.check(case, outputs, file=TENSORS)
    golden.check(case, {"reports": reports}, file=TABLES)


def _direction(golden: GoldenStore, case: GoldenCase, _tmp: Path) -> None:
    inputs = case.inputs()
    norm_id = str(case.params["normalization"])
    normalizer = _normalizer_from_inputs(golden, norm_id, inputs)
    value, per_row = inputs["value"], inputs["per_row"]
    outputs = {
        "raw.shared": decoder_direction_in_raw_space(value, inputs["shared"], normalizer),
        "raw.per_row": decoder_direction_in_raw_space(value, per_row, normalizer),
    }
    delta, reports = build_batched_relative_l2_decoder_delta(
        value,
        direction=per_row,
        normalizer=normalizer,
        token_masks=inputs["token_masks"],
        rho=torch.tensor([0.3, 0.15, 0.3]),
        reference_l2=torch.tensor([35.0, 36.0, 37.0]),
    )
    outputs["relative_l2.delta"] = delta
    golden.check(case, outputs, file=TENSORS)
    golden.check(
        case,
        {
            "reports": [report.to_dict() for report in reports],
            "normalizer_state_scalars": _normalizer_scalars(normalizer),
        },
        file=TABLES,
    )


def _hooks(golden: GoldenStore, case: GoldenCase, _tmp: Path) -> None:
    inputs = case.inputs()
    tuple_block = bool(case.params["tuple_output"])
    x_cal = inputs["x_cal"]
    inputs_by_step = [inputs["x.step0"], inputs["x.step1"]]
    dense_by_step = [inputs["dense.step0"], inputs["dense.step1"]]
    masks, directions = inputs["token_masks"], inputs["directions"]
    rho = torch.tensor(case.params["rho"], dtype=torch.float32)
    schedule = [float(value) for value in case.params["reference_l2_by_invocation"]]
    spec = _block_spec("block_01_resid_post")
    outputs: dict[str, Tensor] = {}
    tables: dict[str, Any] = {}
    for kind in ("decoder", "raw"):
        for norm_id in ("rms", "layernorm_sqrt_d") if kind == "decoder" else ("dense_raw",):
            model = _toy(inputs, tuple_block=tuple_block)
            reports: list[Any] = []
            if kind == "decoder":
                handle = register_relative_l2_decoder_direction_hook(
                    model,
                    spec,
                    direction=directions,
                    normalizer=_fit_normalizer(norm_id, x_cal),
                    token_masks=masks,
                    rho=rho,
                    reference_l2=schedule,
                    reports=reports,
                )
            else:
                handle = register_relative_l2_raw_direction_hook(
                    model,
                    spec,
                    direction=dense_by_step,
                    token_masks=masks,
                    rho=rho,
                    reference_l2=schedule,
                    scale_label="dense_raw",
                    reports=reports,
                )
            counter = HookInvocationCounter(expected=2)
            counter_handle = register_hook_invocation_counter(model, spec, counter=counter)
            with torch.no_grad():
                for step, x in enumerate(inputs_by_step):
                    outputs[f"{kind}.{norm_id}.step{step}"] = model(x)
            handle.remove()
            counter_handle.remove()
            counter.validate()
            tables[f"{kind}.{norm_id}"] = {"reports": _reports(reports), "invocations": counter.observed}
    golden.check(case, outputs, file=TENSORS)
    golden.check(case, tables, file=TABLES)


def _transport(golden: GoldenStore, case: GoldenCase, _tmp: Path) -> None:
    inputs = case.inputs()
    value, delta_one, delta_two = inputs["value"], inputs["delta_one"], inputs["delta_two"]
    channel_first, direction, token_mask = inputs["channel_first"], inputs["direction"], inputs["token_mask"]
    outputs = {
        "apply_token_delta.broadcast": apply_token_delta_to_tensor(value, token_delta=delta_one),
        "apply_token_delta.batched": apply_token_delta_to_tensor(value, token_delta=delta_two),
        "channel_first_to_token_last": channel_first_to_token_last(channel_first),
        "token_last_to_channel_first": token_last_to_channel_first(delta_two, reference=channel_first),
        "token_last_to_channel_first.broadcast": token_last_to_channel_first(delta_one, reference=channel_first),
        "apply_channel_first": apply_token_delta_to_channel_first_tensor(channel_first, token_delta=delta_two),
        "direction.global": apply_decoder_direction_to_tensor(value, direction=direction, alpha=1.5),
        "direction.masked": apply_decoder_direction_to_tensor(
            value, direction=direction, alpha=-0.5, token_mask=token_mask
        ),
        "hook_output.tensor": steer_hook_output_with_mask(
            value, index=None, direction=direction, alpha=2.0, token_mask=token_mask
        ),
        "hook_output.tuple_first_tensor": steer_hook_output_with_mask(
            (None, value), index=None, direction=direction, alpha=2.0
        )[1],
        "hook_output.list_index": steer_hook_output_with_mask(
            [value, value * 2], index=1, direction=direction, alpha=0.5, token_mask=token_mask
        )[1],
        "token_delta_output.tuple": edit_hook_output_with_token_delta((value,), index=None, token_delta=delta_one)[0],
    }
    spec = _block_spec("b1")
    x, direction32, delta32 = inputs["x"], inputs["direction32"], inputs["delta32"]
    registrations: dict[str, Callable[[nn.Module], Any]] = {
        "transport_direction_hook": lambda m: register_transport_direction_hook(
            m, spec, direction=direction32, alpha=0.7, token_mask=token_mask
        ),
        "token_delta_hook": lambda m: register_token_delta_hook(m, spec, token_delta=delta32),
    }
    for name, register in registrations.items():
        model = _toy(inputs)
        handle = register(model)
        with torch.no_grad():
            outputs[name] = model(x)
        handle.remove()
    golden.check(case, outputs, file=TENSORS)


GRID_REQUESTS: tuple[tuple[str, int, Any], ...] = (
    ("auto_1024", 1024, "auto"),
    ("none_4096", 4096, None),
    ("int_32", 1024, 32),
    ("str_4x8", 32, "4x8"),
    ("str_comma", 32, "4,8"),
    ("tuple", 32, (8, 4)),
    ("list_unhashable_legacy_quirk", 32, [8, 4]),
    ("bad_auto", 30, "auto"),
    ("bad_int", 1024, 31),
    ("bad_str", 32, "4x9"),
)


def _masks(golden: GoldenStore, case: GoldenCase, _tmp: Path) -> None:
    grids: dict[str, Any] = {}
    for label, count, grid in GRID_REQUESTS:
        try:
            grids[label] = {"result": list(resolve_token_grid(count, grid))}
        except (TypeError, ValueError) as exc:
            grids[label] = {"error": type(exc).__name__, "message": str(exc)}
    outputs: dict[str, Tensor] = {}
    for name in ("gradient", "box", "noisy", "rgb_box"):
        with Image.open(case.path(f"inputs/{name}.png")) as image:
            image.load()
            for threshold in (0.25, 0.5):
                outputs[f"{name}.grid_4x8.t{threshold}"] = mask_image_to_token_mask(
                    image, token_count=32, token_grid="4x8", threshold=threshold
                )
            outputs[f"{name}.auto_36"] = pixel_mask_to_token_mask(image, token_count=36, token_grid="auto")
    golden.check(case, outputs, file=TENSORS)
    golden.check(case, {"resolve_token_grid": grids}, file=TABLES)


def _latent(golden: GoldenStore, case: GoldenCase, _tmp: Path) -> None:
    inputs = case.inputs()
    family, norm_id = str(case.params["family"]), str(case.params["normalization"])
    sae = _sae_from_inputs(family, inputs)
    normalizer = _normalizer_from_inputs(golden, norm_id, inputs)
    value, token_mask = inputs["value"], inputs["token_mask"]
    raw = value.reshape(-1, HIDDEN).float()
    model_space = raw if uses_raw_activation_space(normalizer.config.type) else normalizer.transform(raw)
    with torch.no_grad():
        acts = sae(model_space).acts
    top = torch.argsort(acts.sum(dim=0), descending=True, stable=True)[:3].tolist()
    thresholds = acts[:, top].mean(dim=0)
    assert top == case.params["feature_ids"]
    torch.testing.assert_close(thresholds, torch.tensor(case.params["thresholds"]), atol=1e-5, rtol=1e-5)
    scaling = torch.tensor(case.params["scaling_factors"])
    outputs = {
        "ablation.global": apply_latent_ablation_to_tensor(value, sae=sae, normalizer=normalizer, feature_id=top[0]),
        "ablation.masked_strength2": apply_latent_ablation_to_tensor(
            value, sae=sae, normalizer=normalizer, feature_id=top[1], strength=2.0, token_mask=token_mask
        ),
        "gated.global": apply_gated_latent_scaling_to_tensor(
            value, sae=sae, normalizer=normalizer, feature_ids=top, thresholds=thresholds, scaling_factors=scaling
        ),
        "gated.masked": apply_gated_latent_scaling_to_tensor(
            value,
            sae=sae,
            normalizer=normalizer,
            feature_ids=top,
            thresholds=thresholds,
            scaling_factors=scaling,
            token_mask=token_mask,
        ),
    }
    model = _toy(inputs)
    handle = register_gated_latent_scaling_hook(
        model,
        _block_spec("b1"),
        sae=sae,
        normalizer=normalizer,
        feature_ids=top[:1],
        thresholds=thresholds[:1],
        scaling_factors=torch.tensor([-1.0]),
    )
    with torch.no_grad():
        outputs["gated_hook.toy_output"] = model(value * 0.1)
    handle.remove()
    golden.check(case, outputs, file=TENSORS)


@dataclass(frozen=True)
class _Environment:
    """The legacy generation environment's calibration-facing fields."""

    environment_id: str
    adapter_name: str
    inference: dict[str, Any]
    fixed_batch_size: int

    @property
    def uses_cfg(self) -> bool:
        if self.adapter_name == "sana_sprint":
            return False
        return float(self.inference["guidance_scale"]) > 1.0


def _calibration(golden: GoldenStore, case: GoldenCase, tmp: Path) -> None:
    inputs = case.inputs()
    steps = int(case.params["steps"])
    accumulator = ResidualRmsAccumulator.create(steps)
    for batch_index, real_count in enumerate((4, 4, 3)):
        for step in range(steps):
            value = inputs[f"batch{batch_index}.step{step}"]
            accumulator.update(step, conditional_rows(value, 4, False)[:real_count])
    environment = _Environment(
        environment_id="golden_env",
        adapter_name="sana_sprint",
        inference={"num_inference_steps": 2, "guidance_scale": 4.5},
        fixed_batch_size=4,
    )
    record = {**case.params["calibration_record"], "residual_rms_l2_by_step": accumulator.scales()}
    path = tmp / "calibration.json"
    path.write_text(json.dumps(record), encoding="utf-8")
    loaded = load_residual_rms(path, environment=environment, layer=14, hook_mode="block_output")
    schedule = validate_relative_l2_schedule(loaded, environment)
    assert schedule is not None
    step_reports = []
    for step in range(2):
        _, reports = build_batched_relative_l2_raw_direction_delta(
            inputs["steer_value"],
            direction=torch.ones(HIDDEN),
            token_masks=inputs["steer_masks"],
            rho=torch.tensor([0.3, 0.0]),
            reference_l2=schedule[step],
        )
        step_reports.append(reports)
    cfg_value = inputs["cfg_value"]
    golden.check(
        case,
        {
            "cfg_conditional_half": conditional_rows(cfg_value, 2, True),
            "no_cfg_rows": conditional_rows(cfg_value, 4, False),
        },
        file=TENSORS,
    )
    golden.check(
        case,
        {
            "squared_l2_sum_by_step": accumulator.squared_l2_sum,
            "token_vectors_by_step": accumulator.token_vectors,
            "residual_rms_l2_by_step": accumulator.scales(),
            "loaded": loaded,
            "validated_schedule": list(schedule),
            "relative_l2_rows_no_cfg": relative_l2_rows(step_reports, batch_size=2, environment=environment),
        },
        file=TABLES,
    )


RUNNERS: dict[str, Callable[[GoldenStore, GoldenCase, Path], None]] = {
    "steering/strength/": _strength,
    "steering/direction/": _direction,
    "steering/hooks/": _hooks,
    "steering/transport/": _transport,
    "steering/masks/": _masks,
    "steering/latent/": _latent,
    "steering/calibration/": _calibration,
}


def _runner(case_id: str) -> Callable[[GoldenStore, GoldenCase, Path], None] | None:
    matches = [runner for prefix, runner in RUNNERS.items() if case_id.startswith(prefix)]
    return matches[0] if len(matches) == 1 else None


def test_every_steering_case_has_a_runner(golden: GoldenStore) -> None:
    ids = golden.ids("steering/")
    assert len(ids) == EXPECTED_CASE_COUNT
    assert [case_id for case_id in ids if _runner(case_id) is None] == []
    assert ids == _steering_ids()


@pytest.mark.parametrize("case_id", _steering_ids())
def test_steering_case(golden: GoldenStore, case_id: str, tmp_path: Path) -> None:
    runner = _runner(case_id)
    assert runner is not None, f"no runner for {case_id}"
    runner(golden, golden.case(case_id), tmp_path)
