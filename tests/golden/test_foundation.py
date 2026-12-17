"""Golden equivalence of the foundation layers: groups ``sae/``, ``train/``, ``hooks/`` and ``data/``.

Each case has a runner below that feeds ``case.inputs()`` to the ported code
the way the generator fed them to the legacy code and compares with
``golden.check``. Toy units start from the stored calibrated parameters and
normalizer tensors (``golden_foundation_support.toy_trainer``); cases whose
inputs are seeded draws that the generator did not store (the seeded SAE
initialisation, the stream producers, the bookkeeping moments, the prompt
producer) draw them again the same way, and their compare specs absorb
float32 kernel differences between CPUs.

The legacy files the generator read and d-scope does not ship are reproduced
verbatim below: the ``sana_visual_resid_mid.yaml`` hook config and the
multi-step environments of the benchmark protocol (``configs/paper/
steering_benchmark/protocol.yaml`` keeps only the one-step ones).
"""

from __future__ import annotations

import copy
import fnmatch
import json
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml
from golden_evidence_support import D_IN, EXPANSION, TOP_K, strip_volatile, unit_config
from golden_foundation_support import (
    FAMILIES,
    ListStream,
    ToyTransformer,
    checkpoint_layout,
    dit_like_activations,
    fit_normalizer,
    jsonable,
    model_space,
    normalizer_scalars,
    normalizer_tensors,
    parameters,
    prefixed,
    threshold_margin,
    topk_margin,
    toy_trainer,
    trainer_config_kwargs,
)
from golden_support import GoldenCase, GoldenStore
from torch import Tensor

from dscope.applications.suppression._io import generator_config
from dscope.data import PromptBatchSampler, load_prompt_jsonl, partition_prompts, split_prompts
from dscope.data.prompts import parse_prompt_record
from dscope.hooks import (
    ActivationCapture,
    HookSpec,
    load_hook_specs,
    normalize_activation,
    resolve_module_path,
    transformer_block_hook_spec,
)
from dscope.hooks.capture import select_activation
from dscope.hooks.patch import reconstruction_patch
from dscope.hooks.specs import hook_spec_from_mapping
from dscope.models import get_visual_adapter
from dscope.models._dtype import resolve_torch_dtype
from dscope.models.base import AdapterBatch
from dscope.models.environment import load_yaml_mapping, resolve_environment
from dscope.models.pixart import build_pixart_call_kwargs
from dscope.models.registry import normalize_adapter_name, registered_adapters
from dscope.models.sana import build_sana_sprint_call_kwargs, build_sana_teacher_call_kwargs
from dscope.sae.auxk import DeadFeatureTracker, compute_auxk_loss
from dscope.sae.base import mean_l0
from dscope.sae.checkpoint import load_checkpoint
from dscope.sae.factory import build_sae, load_sae_config, sae_type_of
from dscope.sae.jumprelu import JumpReLUSAE, JumpReLUSAEConfig, heaviside_step, jump_relu
from dscope.sae.losses import explained_variance, mse_loss
from dscope.sae.normalize import uses_raw_activation_space
from dscope.train.config import SAEUnitSpec
from dscope.train.multi import BestCheckpointState, build_unit_trainer_config, run_multi_training
from dscope.train.producer import MultiPromptActivationProducer
from dscope.train.streams.base import ActivationBatch
from dscope.train.streams.double_buffer import (
    DoubleBufferActivationStream,
    coerce_activation_batch,
    flatten_activation,
    resolve_storage_dtype,
)
from dscope.train.streams.multi_layer import MultiLayerActivationStream, MultiLayerProducerBatch
from dscope.train.streams.on_the_fly import OnTheFlyActivationStream
from dscope.train.trainer import SAETrainer, SAETrainerConfig, ValidationMoments

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = Path(__file__).resolve().parent / "fixtures"
CONFIGS = ROOT / "configs"
GROUPS = {"sae/": 28, "train/": 12, "hooks/": 3, "data/": 2}
CASE_IDS = [case_id for group in GROUPS for case_id in GoldenStore(FIXTURES).ids(group)]
TENSORS = "outputs.safetensors"
TABLES = "outputs.json"
HIDDEN = 32

Runner = Callable[[GoldenStore, GoldenCase, Path], None]

# ---------------------------------------------------------------------------
# sae/
# ---------------------------------------------------------------------------


def _dead_mask() -> Tensor:
    """The fixed TopK dead-feature mask of the forward cases: every feature whose index is a multiple of 3."""
    return torch.arange(D_IN * EXPANSION) % 3 == 0


def _normalizer_fit(golden: GoldenStore, case: GoldenCase, _tmp: Path) -> None:
    inputs = case.inputs()
    norm_id = case.id.split("/")[1].removeprefix("normalizer__")
    normalizer = fit_normalizer(norm_id, inputs["x_cal"])
    assert (normalizer.config.type, normalizer.config.center) == (case.params["type"], case.params["center"])
    transformed = normalizer.transform(inputs["x_eval"])
    tensors = {**normalizer_tensors(normalizer, "state."), "transform": transformed}
    if normalizer.config.type != "layernorm_sqrt_d":
        tensors["inverse_of_transform"] = normalizer.inverse(transformed)
    golden.check(case, tensors, file=TENSORS)
    golden.check(
        case,
        {
            "state_scalars": normalizer_scalars(normalizer),
            "input_statistics": normalizer.input_statistics(),
            "fitted": normalizer.fitted,
            "uses_raw_activation_space": uses_raw_activation_space(normalizer.config.type),
        },
        file=TABLES,
    )


def _sae_forward(golden: GoldenStore, case: GoldenCase, _tmp: Path) -> None:
    inputs = case.inputs()
    family, norm_id = str(case.params["family"]), str(case.params["normalization"])
    assert case.params["trainer_config"] == trainer_config_kwargs(family, norm_id)
    trainer = toy_trainer(inputs, family, norm_id)
    sae = trainer.sae
    x_eval = inputs["x_eval"]
    x_model = model_space(trainer.normalizer, x_eval)
    dead_mask = _dead_mask() if family == "topk" else None
    with torch.no_grad():
        output = sae(x_model, dead_feature_mask=dead_mask)
        decoded = sae.decoder(output.acts)
    margins: dict[str, float] = {}
    if family == "topk":
        margins["topk"] = topk_margin(torch.relu(output.preacts), TOP_K)
    if isinstance(sae, JumpReLUSAE):
        margins["jumprelu_threshold"] = threshold_margin(output.preacts[output.preacts > 0], sae.threshold.detach()[0])

    # One trainer update from the calibrated state; TopK first ages the masked features past the dead window.
    if family == "topk":
        tracker_state = trainer.dead_tracker.state_dict()
        tracker_state["tokens_seen"] = 1000
        tracker_state["last_active_at"] = torch.where(_dead_mask(), 0, 1000).long()
        trainer.dead_tracker.load_state_dict(tracker_state)
    trainer_dead_mask = trainer.dead_tracker.dead_mask.clone()
    pending = trainer.enqueue_update({"x": x_eval, "metadata": {}}, batch_size_tokens=x_eval.shape[0])
    grads = {f"grad.{name}": parameter.grad.detach().clone() for name, parameter in sae.named_parameters()}

    tensors = {
        "x_model": x_model,
        "preacts": output.preacts,
        "acts": output.acts,
        "x_hat": output.x_hat,
        "decoded": decoded,
        "active_feature_indices": output.active_feature_indices,
        "auxk_loss": output.auxk_loss,
        "sparsity_loss": output.sparsity_loss,
        "trainer_dead_mask": trainer_dead_mask,
        **grads,
        **parameters(sae, "post_step."),
        "dead_tracker.last_active_at": trainer.dead_tracker.last_active_at,
        "dead_tracker.activation_counts": trainer.dead_tracker.activation_counts,
    }
    if isinstance(sae, JumpReLUSAE):
        tensors["threshold"] = sae.threshold.detach()
    golden.check(case, tensors, file=TENSORS)
    golden.check(
        case,
        {
            "sae_config": sae.config.as_dict(),
            "trainer_config": trainer.config.as_dict(),
            "input_statistics": trainer.input_statistics,
            "forward": {
                "mean_l0": float(mean_l0(output.acts)),
                "mse": float(mse_loss(output.x_hat, x_model)),
                "explained_variance": float(explained_variance(output.x_hat, x_model)),
                "auxk_loss": float(output.auxk_loss),
                "sparsity_loss": float(output.sparsity_loss),
            },
            "trainer_update": {
                "loss": float(pending.loss),
                "reconstruction_loss": float(pending.reconstruction_loss),
                "auxk_loss": float(pending.auxk_loss),
                "sparsity_loss": float(pending.sparsity_loss),
                "mean_l0": float(pending.mean_l0),
                "effective_sparsity_coefficient": pending.effective_sparsity_coefficient,
                "steps_completed": trainer.state.steps_completed,
                "tokens_seen": trainer.state.tokens_seen,
                "dead_tracker_tokens_seen": trainer.dead_tracker.tokens_seen,
            },
            "margins": margins,
        },
        file=TABLES,
    )


def _seeded_sae(family: str, params: Mapping[str, Any]) -> Any:
    torch.manual_seed(int(params.get("torch_manual_seed", 0)))
    return build_sae(
        sae_type=family,  # type: ignore[arg-type]
        input_dim=int(params.get("input_dim", D_IN)),
        expansion_factor=int(params.get("expansion_factor", EXPANSION)),
        decoder_unit_norm=True,
        top_k=int(params.get("top_k", TOP_K)),
        jumprelu_initial_threshold=1e-3,
        jumprelu_bandwidth=1e-3,
        jumprelu_initial_l0=12 if family == "jumprelu" else None,
    )


def _sae_init(golden: GoldenStore, case: GoldenCase, _tmp: Path) -> None:
    sae = _seeded_sae(case.id.split("/")[1], case.params)
    golden.check(case, {**parameters(sae), "decoder_directions": sae.decoder_directions()})


def _factory_configs(golden: GoldenStore, case: GoldenCase, _tmp: Path) -> None:
    families = {}
    for family in FAMILIES:
        sae = _seeded_sae(family, {})
        config_dict = sae.config.as_dict()
        families[family] = {
            "as_dict": config_dict,
            "n_features": sae.config.n_features,
            "sae_type_of": sae_type_of(sae),
            "reloaded_type": type(load_sae_config(config_dict)).__name__,
        }
    golden.check(
        case,
        {
            "families": families,
            "legacy_default_type_without_sae_type": type(load_sae_config({"input_dim": 4})).__name__,
        },
    )


def _auxk_loss(golden: GoldenStore, case: GoldenCase, _tmp: Path) -> None:
    inputs = case.inputs()
    auxk_k = int(case.params["auxk_k"])
    tensors = {"preacts": inputs["preacts"], "residual": inputs["residual"], "decoder_weight": inputs["decoder_weight"]}
    losses = {
        f"loss.{name}": compute_auxk_loss(**tensors, dead_feature_mask=mask, auxk_k=auxk_k)
        for name, mask in prefixed(inputs, "mask.").items()
    }
    losses["loss.mask_none"] = compute_auxk_loss(**tensors, dead_feature_mask=None, auxk_k=auxk_k)
    golden.check(case, losses)


def _dead_feature_tracker(golden: GoldenStore, case: GoldenCase, _tmp: Path) -> None:
    params = case.params
    tracker = DeadFeatureTracker(int(params["n_features"]), examples_until_dead=int(params["examples_until_dead"]))
    history = []
    for kind, value, tokens in params["updates"]:
        if kind == "indices":
            tracker.update(torch.tensor(value, dtype=torch.long), batch_tokens=int(tokens))
        else:
            tracker.update_from_activations(torch.tensor(value, dtype=torch.float32))
        summary = tracker.summary()
        history.append(
            {
                "dead_mask": tracker.dead_mask.tolist(),
                "dead_count": summary.dead_count,
                "dead_ratio": summary.dead_ratio,
                "tokens_seen": summary.tokens_seen,
                "activation_frequency": summary.activation_frequency,
                "last_active_at": tracker.last_active_at.tolist(),
                "activation_counts": tracker.activation_counts.tolist(),
            }
        )
    golden.check(case, {"history": history})


def _ste_functions(golden: GoldenStore, case: GoldenCase, _tmp: Path) -> None:
    inputs = case.inputs()
    bandwidth = float(case.params["bandwidth"])
    results: dict[str, Tensor] = {}
    for name, function in (("jump_relu", jump_relu), ("heaviside_step", heaviside_step)):
        x = inputs["x"].clone().requires_grad_(True)
        threshold = inputs["threshold"].clone().requires_grad_(True)
        out = function(x, threshold, bandwidth=bandwidth)
        (out * inputs["weights"]).sum().backward()
        assert x.grad is not None and threshold.grad is not None
        results[f"{name}.forward"] = out.detach()
        results[f"{name}.grad_x"] = x.grad.detach()
        results[f"{name}.grad_threshold"] = threshold.grad.detach()
    golden.check(case, results)


def _threshold_for_l0(golden: GoldenStore, case: GoldenCase, _tmp: Path) -> None:
    inputs = case.inputs()
    sae = JumpReLUSAE(JumpReLUSAEConfig(input_dim=D_IN, expansion_factor=EXPANSION))
    sae.load_state_dict(prefixed(inputs, "sae."))
    max_tokens = int(case.params["max_tokens"])
    thresholds = {
        str(target): sae.initialize_threshold_for_l0(inputs["x_cal"], target_l0=int(target), max_tokens=max_tokens)
        for target in case.params["targets"]
    }
    golden.check(case, {"thresholds": thresholds})


# ---------------------------------------------------------------------------
# train/
# ---------------------------------------------------------------------------


def _adam_moments(trainer: SAETrainer) -> dict[str, Tensor]:
    state = trainer.optimizer.state_dict()["state"]
    moments = {}
    for index, (name, _) in enumerate(trainer.sae.named_parameters()):
        moments[f"adam.exp_avg.{name}"] = state[index]["exp_avg"]
        moments[f"adam.exp_avg_sq.{name}"] = state[index]["exp_avg_sq"]
    return moments


def _trainer_steps(golden: GoldenStore, case: GoldenCase, _tmp: Path) -> None:
    inputs = case.inputs()
    params = case.params
    family, norm_id = str(params["family"]), str(params["normalization"])
    assert params["trainer_config"] == trainer_config_kwargs(family, norm_id, examples_until_dead=64)
    trainer = toy_trainer(inputs, family, norm_id, examples_until_dead=64)
    validation = params["validation"]
    steps, batch_tokens = int(params["steps"]), int(params["batch_size_tokens"])
    rows = trainer.train_steps(
        ListStream([inputs[f"batch.{i}"] for i in range(steps)]),
        steps=steps,
        batch_size_tokens=batch_tokens,
        validation_stream=ListStream([inputs[f"val.{j}"] for j in range(int(validation["batches"]))]),
        validation_batch_size_tokens=int(validation["batch_size_tokens"]),
        validation_batches=int(validation["batches"]),
        validation_every_steps=int(validation["every_steps"]),
    )
    golden.check(
        case,
        {
            **parameters(trainer.sae, "final."),
            **_adam_moments(trainer),
            "dead_tracker.last_active_at": trainer.dead_tracker.last_active_at,
            "dead_tracker.activation_counts": trainer.dead_tracker.activation_counts,
        },
        file=TENSORS,
    )
    golden.check(
        case,
        {
            "metrics": strip_volatile(rows),
            "state": {"steps_completed": trainer.state.steps_completed, "tokens_seen": trainer.state.tokens_seen},
        },
        file=TABLES,
    )


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _multi_sae(golden: GoldenStore, case: GoldenCase, tmp: Path) -> None:
    config = case.inputs("inputs.json")["config"]
    run_dir = tmp / "multi_sae_run"
    run_dir.mkdir()
    summary = run_multi_training(copy.deepcopy(config), output_dir=run_dir)
    tensors: dict[str, Tensor] = {}
    layouts: dict[str, Any] = {}
    unit_metrics: dict[str, Any] = {}
    unit_statistics: dict[str, Any] = {}
    for unit in config["sae_units"]:
        unit_id = unit["id"]
        unit_dir = run_dir / "units" / unit_id
        unit_metrics[unit_id] = strip_volatile(_read_jsonl(unit_dir / "metrics.jsonl"))
        statistics = json.loads((unit_dir / "input_statistics.json").read_text(encoding="utf-8"))
        statistics.pop("normalizer_state_sha256", None)
        unit_statistics[unit_id] = statistics
        for role in ("latest", "best"):
            raw = torch.load(unit_dir / "checkpoints" / f"{role}.pt", map_location="cpu", weights_only=False)
            layouts[f"{unit_id}/{role}"] = checkpoint_layout(raw)
            for key, value in raw["sae_state_dict"].items():
                tensors[f"{unit_id}/{role}/sae.{key}"] = value
            for key, value in raw["normalizer"].items():
                if isinstance(value, Tensor):
                    tensors[f"{unit_id}/{role}/normalizer.{key}"] = value
    summary_clean = strip_volatile(summary)
    for unit_summary in summary_clean.get("units", {}).values():
        unit_summary.pop("normalizer_state_sha256", None)
    golden.check(case, tensors, file=TENSORS)
    golden.check(
        case,
        {
            "summary": summary_clean,
            "unit_metrics": unit_metrics,
            "unit_input_statistics": unit_statistics,
            "validation_metrics": strip_volatile(_read_jsonl(run_dir / "validation_metrics.jsonl")),
            "selection": json.loads((run_dir / "selection.json").read_text(encoding="utf-8")),
            "normalization_statistics": json.loads(
                (run_dir / "normalization_statistics.json").read_text(encoding="utf-8")
            ),
            "checkpoint_layouts": layouts,
        },
        file=TABLES,
    )


def _checkpoint_roundtrip(golden: GoldenStore, case: GoldenCase, tmp: Path) -> None:
    inputs = case.inputs("inputs.safetensors")
    metadata = case.inputs("inputs.json")["metadata"]
    family, norm_id = str(case.params["family"]), str(case.params["normalization"])
    trainer = toy_trainer(inputs, family, norm_id)
    steps = int(case.params["steps_before_save"])
    trainer.train_steps(ListStream([inputs[f"batch.{i}"] for i in range(steps)]), steps=steps, batch_size_tokens=64)
    path = tmp / f"{family}.pt"
    trainer.save(str(path), metadata=metadata, include_optimizer=bool(case.params["include_optimizer"]))
    raw = torch.load(path, map_location="cpu", weights_only=False)
    bundle = load_checkpoint(path)
    # The evaluation rows of the toy draw were not stored as an input; draw them again (recorded as an output).
    x_eval = dit_like_activations(320, D_IN, seed=100)[256:].clone()
    with torch.no_grad():
        original = trainer.sae(model_space(trainer.normalizer, x_eval))
        reloaded = bundle.sae(model_space(bundle.normalizer, x_eval))
    golden.check(
        case,
        {
            "layout": checkpoint_layout(raw),
            "bundle": {
                "sae_class": type(bundle.sae).__name__,
                "normalizer_config": bundle.normalizer.config.as_dict(),
                "metadata": bundle.metadata,
                "trainer_state_keys": sorted(bundle.trainer_state),
                "optimizer_state_present": bundle.optimizer_state is not None,
                "reloaded_equals_original": bool(torch.equal(original.x_hat, reloaded.x_hat)),
            },
        },
        file=TABLES,
    )
    golden.check(
        case,
        {
            **{f"sae.{key}": value for key, value in raw["sae_state_dict"].items()},
            "x_eval": x_eval,
            "reloaded_x_hat": reloaded.x_hat,
            "reloaded_acts": reloaded.acts,
        },
        file=TENSORS,
    )


def _producer_factory(seed: int, tokens: int, kind: str) -> Callable[[], Any]:
    """``torch.randn(2, tokens, 6)`` per call from one seeded generator, as a tensor, batch, or dict."""
    generator = torch.Generator().manual_seed(seed)
    calls = {"n": 0}

    def produce() -> Any:
        calls["n"] += 1
        x = torch.randn(2, tokens, 6, generator=generator)
        if kind == "tensor":
            return x
        if kind == "batch":
            return ActivationBatch(x=x, metadata={"call": calls["n"]})
        return {"x": x, "metadata": {"call": calls["n"]}}

    return produce


def _streams(golden: GoldenStore, case: GoldenCase, _tmp: Path) -> None:
    batches: dict[str, Tensor] = {}
    meta: dict[str, Any] = {}
    for kind in ("tensor", "batch", "dict"):
        stream = DoubleBufferActivationStream(
            _producer_factory(5, 7, kind), buffer_tokens=20, seed=3, shuffle=True, storage_dtype="bf16"
        )
        for step in range(5):
            batch = stream.next_batch(9)
            batches[f"double_buffer.{kind}.{step}"] = batch["x"]
            meta[f"double_buffer.{kind}.{step}"] = strip_volatile(batch["metadata"])
    stream = DoubleBufferActivationStream(_producer_factory(6, 7, "tensor"), buffer_tokens=20, shuffle=False)
    for step in range(3):
        batches[f"double_buffer.noshuffle.{step}"] = stream.next_batch(9)["x"]

    generator = torch.Generator().manual_seed(8)

    def multi_producer() -> MultiLayerProducerBatch:
        base = torch.randn(3, 5, 4, generator=generator)
        return MultiLayerProducerBatch(x={"a": base, "b": base * 2 + 1}, metadata={"n": 1})

    multi = MultiLayerActivationStream(multi_producer, activation_names=["a", "b"], buffer_tokens=24, seed=2)
    for step in range(4):
        batch = multi.next_batch(10)
        for name, value in batch["x"].items():
            batches[f"multi_layer.{step}.{name}"] = value
        meta[f"multi_layer.{step}"] = strip_volatile(batch["metadata"])

    on_the_fly = OnTheFlyActivationStream(_producer_factory(9, 6, "dict"))
    for step in range(2):
        batch = on_the_fly.next_batch(10)
        batches[f"on_the_fly.{step}"] = batch["x"]
        meta[f"on_the_fly.{step}"] = strip_volatile(batch["metadata"])

    helpers = {
        "flatten_1d": list(flatten_activation(torch.zeros(5)).shape),
        "flatten_4d": list(flatten_activation(torch.zeros(2, 3, 4, 5)).shape),
        "coerce_dict_shape": list(coerce_activation_batch({"x": torch.zeros(2, 3, 4)}).x.shape),
        "storage_dtypes": {
            name: str(resolve_storage_dtype(name, torch.float32))  # type: ignore[arg-type]
            for name in ("preserve", "bf16", "fp16", "fp32")
        },
    }
    golden.check(case, batches, file=TENSORS)
    golden.check(case, {"metadata": meta, "helpers": helpers}, file=TABLES)


def _bookkeeping(golden: GoldenStore, case: GoldenCase, _tmp: Path) -> None:
    moments = ValidationMoments()
    generator = torch.Generator().manual_seed(12)
    parts = []
    for _ in range(3):
        target = torch.randn(10, 4, generator=generator)
        recon = target + 0.1 * torch.randn(10, 4, generator=generator)
        residual = target - recon
        part = ValidationMoments(
            total_values=residual.numel(),
            target_sum=float(target.sum()),
            target_sum_squares=float(target.square().sum()),
            residual_sum=float(residual.sum()),
            residual_sum_squares=float(residual.square().sum()),
            positive_assignments=int((recon > 0).sum()),
        )
        moments.add(part)
        parts.append(part)
    best = BestCheckpointState()
    history = []
    for step, mse in ((2, 0.5), (4, 0.4), (6, 0.4), (8, 0.45), (10, 0.3)):
        improved = best.consider(
            {
                "step": step,
                "validation_mse": mse,
                "validation_dead_feature_ratio": 0.1,
                "validation_explained_variance": 1 - mse,
                "validation_mean_l0": 7.0,
            }
        )
        history.append({"step": step, "improved": improved, **best.as_dict()})
    warmup = {}
    for warmup_steps in (0, 4):
        torch.manual_seed(0)
        trainer = SAETrainer(
            SAETrainerConfig(**{**trainer_config_kwargs("vanilla_l1", "none"), "sparsity_warmup_steps": warmup_steps})
        )
        values = []
        for completed in range(6):
            trainer.state.steps_completed = completed
            values.append(trainer._effective_sparsity_coefficient())
        warmup[str(warmup_steps)] = values
    unit = SAEUnitSpec.from_mapping(unit_config("jumprelu", "mean_center_geometric_median"))
    golden.check(
        case,
        {
            "moments": moments,
            "moment_parts": parts,
            "moments_metrics": moments.metrics(input_dim=4),
            "best_history": history,
            "effective_sparsity_coefficient": warmup,
            "unit_spec": unit.as_dict(),
            "trainer_config": build_unit_trainer_config(unit, input_dim=1152, device="cpu").as_dict(),
        },
    )


# ---------------------------------------------------------------------------
# hooks/
# ---------------------------------------------------------------------------

# Reference hook specification for the SANA visual residual stream.
LEGACY_SANA_VISUAL_RESID_MID = """\
activation_source: visual
activation_type: visual_resid_post
hook_template:
  name: block_{layer:02d}_resid_post
  module_path: transformer_blocks.{layer}
  activation_type: visual_resid_post
  io: output
hooks:
  - name: block_mid_resid_post
    module_path: transformer_blocks.12
    activation_type: visual_resid_post
    io: output
"""

# The multi-step environments of the legacy benchmark protocol at v0.2.0, in protocol order after the
# one-step ones; ``configs/paper/steering_benchmark/protocol.yaml`` ships only the one-step environments.
LEGACY_MULTI_STEP_ENVIRONMENTS = """\
- id: sana_distilled_steps4
  family: sana
  adapter: sana_sprint
  checkpoint: Efficient-Large-Model/Sana_Sprint_0.6B_1024px_diffusers
  revision: aa76e7f4f4928f378716b6716a2130fba3caf5b1
  kind: distilled
  inference_steps: 4
  guidance_scale: 0.0
  fixed_batch_size: 8
  token_grid: [32, 32]
- id: nitro_distilled_steps4
  family: nitro
  adapter: nitro_pixart
  checkpoint: amd/Nitro-1-PixArt
  revision: c10ef2c0f540640acf07d31d7492dc6aa5e68c09
  base_checkpoint: PixArt-alpha/PixArt-Sigma-XL-2-1024-MS
  base_revision: e102b3591cc82e97071b8b4cb90d834d0c487207
  kind: distilled
  inference_steps: 4
  guidance_scale: 0.0
  timesteps: [400, 300, 200, 100]
  production_status: ready
  inference_interpretation: four_step_extrapolation_of_one_step_weights
  fixed_batch_size: 8
  token_grid: [64, 64]
- id: sana_teacher_steps8
  family: sana
  adapter: sana_teacher
  checkpoint: Efficient-Large-Model/Sana_Sprint_0.6B_1024px_teacher_diffusers
  revision: f00634c16ca31b8bd68a938516caeac766192fc2
  kind: teacher
  inference_steps: 8
  guidance_scale: 4.5
  fixed_batch_size: 4
  token_grid: [32, 32]
- id: sana_teacher_steps20
  family: sana
  adapter: sana_teacher
  checkpoint: Efficient-Large-Model/Sana_Sprint_0.6B_1024px_teacher_diffusers
  revision: f00634c16ca31b8bd68a938516caeac766192fc2
  kind: teacher
  inference_steps: 20
  guidance_scale: 4.5
  fixed_batch_size: 4
  token_grid: [32, 32]
- id: pixart_teacher_steps8
  family: nitro
  adapter: pixart_sigma
  checkpoint: PixArt-alpha/PixArt-Sigma-XL-2-1024-MS
  revision: e102b3591cc82e97071b8b4cb90d834d0c487207
  kind: teacher
  inference_steps: 8
  guidance_scale: 4.5
  fixed_batch_size: 4
  token_grid: [64, 64]
- id: pixart_teacher_steps20
  family: nitro
  adapter: pixart_sigma
  checkpoint: PixArt-alpha/PixArt-Sigma-XL-2-1024-MS
  revision: e102b3591cc82e97071b8b4cb90d834d0c487207
  kind: teacher
  inference_steps: 20
  guidance_scale: 4.5
  fixed_batch_size: 4
  token_grid: [64, 64]
"""


def _toy_model(inputs: Mapping[str, Tensor], *, tuple_block: bool) -> ToyTransformer:
    model = ToyTransformer(HIDDEN, tuple_block=tuple_block).float()
    model.load_state_dict(prefixed(inputs, "toy."))
    model.train(False)
    return model


class _Holder:
    """An object exposing ``last_hidden_state`` / ``hidden_states`` like a transformers model output."""

    def __init__(self, **values: Any) -> None:
        self.__dict__.update(values)


def _capture(golden: GoldenStore, case: GoldenCase, _tmp: Path) -> None:
    inputs = case.inputs()
    model = _toy_model(inputs, tuple_block=True)
    specs = [
        transformer_block_hook_spec(layer=0, hook_mode="block_output"),
        transformer_block_hook_spec(layer=1, hook_mode="block_output"),
        transformer_block_hook_spec(layer=2, hook_mode="block_update"),
        HookSpec(
            name="block_02_input", module_path="transformer_blocks.2", activation_type="visual_resid_pre", io="input"
        ),
        HookSpec(name="proj_out_1", module_path="transformer_blocks.1.proj", activation_type="linear", io="output"),
    ]
    assert [spec.__dict__ for spec in specs] == case.params["specs"]
    with ActivationCapture(model, specs) as capture, torch.no_grad():
        final = model(inputs["x"])
        captured = capture.tensors()
    tensors = {f"capture.{name}": value for name, value in captured.items()}
    tensors["final"] = final
    patch_x = torch.arange(6.0).reshape(2, 3)
    patch_hat = patch_x.flip(0)
    tensors["patch.replace"] = reconstruction_patch(patch_x, patch_hat)
    tensors["patch.delta_beta0.5"] = reconstruction_patch(patch_x, patch_hat, mode="delta", beta=0.5)
    shapes = {
        "1d": list(normalize_activation(torch.zeros(5)).shape),
        "2d": list(normalize_activation(torch.zeros(3, 5)).shape),
        "4d": list(normalize_activation(torch.zeros(2, 3, 4, 5)).shape),
        "tuple_first_tensor": list(normalize_activation((None, torch.zeros(2, 3, 5))).shape),
        "index": list(normalize_activation((torch.zeros(1, 2, 3), torch.zeros(4, 5)), index=1).shape),
        "last_hidden_state": list(normalize_activation(_Holder(last_hidden_state=torch.zeros(1, 7, 3))).shape),
        "hidden_states": list(
            select_activation(_Holder(hidden_states=[torch.zeros(1), torch.zeros(2, 2)]), None).shape
        ),
    }
    golden.check(case, tensors, file=TENSORS)
    golden.check(case, {"normalize_activation_shapes": shapes}, file=TABLES)


def _specs(golden: GoldenStore, case: GoldenCase, tmp: Path) -> None:
    mid = tmp / "sana_visual_resid_mid.yaml"
    mid.write_text(LEGACY_SANA_VISUAL_RESID_MID, encoding="utf-8")
    pixart = CONFIGS / "hooks" / "pixart_visual_resid_all.yaml"
    loaded = {
        "sana_visual_resid_mid": [spec.__dict__ for spec in load_hook_specs(mid)],
        "sana_visual_resid_mid@layer14": [spec.__dict__ for spec in load_hook_specs(mid, layer=14)],
        "pixart_visual_resid_all@layer14": [spec.__dict__ for spec in load_hook_specs(pixart, layer=14)],
    }
    generated = {
        f"{mode}@{layer}": transformer_block_hook_spec(layer=layer, hook_mode=mode).__dict__
        for mode in ("block_output", "block_update")
        for layer in (2, 8, 14, 20, 26)
    }
    model = ToyTransformer(HIDDEN)
    resolution: dict[str, Any] = {}
    for path in ("transformer_blocks.1", "transformer_blocks.2.proj", "transformer_blocks.5", "missing", "a..b"):
        try:
            resolution[path] = type(resolve_module_path(model, path)).__name__
        except (AttributeError, TypeError, ValueError) as exc:
            resolution[path] = {"error": type(exc).__name__}
    mapping = hook_spec_from_mapping(
        {"name": "n", "module_path": "m.0", "activation_type": "t", "io": "output", "index": 1}
    ).__dict__
    golden.check(case, {"loaded": loaded, "generated": generated, "resolution": resolution, "mapping": mapping})


CALL_KWARGS_BUILDERS: dict[str, Callable[..., dict[str, Any]]] = {
    "sana_sprint": build_sana_sprint_call_kwargs,
    "sana_teacher": build_sana_teacher_call_kwargs,
    "nitro_pixart": build_pixart_call_kwargs,
    "pixart_sigma": build_pixart_call_kwargs,
}


def _call_kwargs(golden: GoldenStore, case: GoldenCase, _tmp: Path) -> None:
    benchmark = CONFIGS / "paper" / "steering_benchmark"
    protocol = load_yaml_mapping(benchmark / "protocol.yaml")
    protocol["model_environments"] = [*protocol["model_environments"], *yaml.safe_load(LEGACY_MULTI_STEP_ENVIRONMENTS)]
    sources = {
        "protocol.yaml": protocol,
        "run.yaml": load_yaml_mapping(benchmark / "run.yaml"),
    }
    environments: dict[str, Any] = {}
    for label, source in sources.items():
        for raw in source["model_environments"]:
            environment = resolve_environment(source, raw["id"], device="cpu", cache_dir=None, local_files_only=True)
            call = CALL_KWARGS_BUILDERS[environment.adapter_name](
                environment.model_config, ["p0", "p1"], environment.inference
            )
            environments[f"{label}:{raw['id']}"] = {"environment": environment, "call_kwargs": call}
    suppression = load_yaml_mapping(CONFIGS / "paper" / "style_suppression" / "common10.yaml")
    style_models = {
        family: generator_config(suppression, family, device="cpu", cache_dir=None, local_files_only=True)
        for family in suppression["models"]
    }
    for family, (model_config, inference, _batch) in style_models.items():
        builder = CALL_KWARGS_BUILDERS[model_config["adapter"]]
        environments[f"style:{family}"] = {"call_kwargs": builder(model_config, ["p0"], inference)}
    try:
        build_sana_sprint_call_kwargs({}, ["p"], {"num_inference_steps": 1, "intermediate_timesteps": 1.3})
        sprint_error = None
    except ValueError as exc:
        sprint_error = str(exc)
    golden.check(
        case,
        {
            "environments": jsonable(environments),
            "style_model_configs": jsonable(style_models),
            "sprint_intermediate_timesteps_error": sprint_error,
            "dtypes": {
                name: str(resolve_torch_dtype(name))
                for name in ("bf16", "bfloat16", "fp16", "float16", "fp32", "float32")
            },
            "adapter_names": {name: normalize_adapter_name(name) for name in ("SANA-Sprint", " nitro_pixart ")},
            "registered_adapters_ported": [name for name in registered_adapters() if name != "gemma_text_encoder"],
            "visual_adapter_classes": {
                name: type(get_visual_adapter(name)).__name__
                for name in ("sana_sprint", "sana_teacher", "nitro_pixart", "pixart_sigma")
            },
        },
    )


# ---------------------------------------------------------------------------
# data/
# ---------------------------------------------------------------------------


def _splits(golden: GoldenStore, case: GoldenCase, _tmp: Path) -> None:
    dataset = load_prompt_jsonl(case.path("inputs/prompts.jsonl"))
    split, partition = case.params["split"], case.params["partition"]
    train, validation = split_prompts(
        dataset, validation_fraction=float(split["validation_fraction"]), seed=int(split["seed"])
    )
    p_train, p_validation, p_evaluation = partition_prompts(
        dataset,
        validation_fraction=float(partition["validation_fraction"]),
        evaluation_fraction=float(partition["evaluation_fraction"]),
        seed=int(partition["seed"]),
    )
    sampler = PromptBatchSampler(list(dataset)[:23], batch_size=5, seed=3, shuffle=True)
    sampler_drop = PromptBatchSampler(list(dataset)[:23], batch_size=5, seed=3, shuffle=False, drop_last=True)
    errors = {}
    for label, row in (("missing_prompt", {"id": "x"}), ("empty_prompt", {"prompt": ""})):
        try:
            parse_prompt_record(row, fallback_id=1)
            errors[label] = None
        except ValueError as exc:
            errors[label] = str(exc)
    golden.check(
        case,
        {
            "first_records": list(dataset)[:12],
            "split": {"train": [r.id for r in train], "validation": [r.id for r in validation]},
            "partition": {
                "train_count": len(p_train),
                "train_first": [r.id for r in p_train][:50],
                "validation": [r.id for r in p_validation],
                "evaluation": [r.id for r in p_evaluation],
            },
            "shuffled_seed7": [r.id for r in dataset.shuffled(7)][:30],
            "sampler": [[r.id for r in batch] for batch in sampler],
            "sampler_no_shuffle_drop_last": [[r.id for r in batch] for batch in sampler_drop],
            "errors": errors,
        },
    )


class FakeAdapter:
    """Producer adapter stand-in: ``randn(len(prompts), 2, 3, generator) + i`` for the i-th hook spec."""

    def __init__(self) -> None:
        self.device = torch.device("cpu")

    def capture_visual_activations(self, prompts: Any, hook_specs: Any, inference: Any, *, generator: Any) -> Any:
        draws = torch.randn(len(prompts), 2, 3, generator=generator)
        return AdapterBatch(
            value={spec.name: draws + index for index, spec in enumerate(hook_specs)},
            metadata={"model": "fake", "inference": dict(inference)},
        )


PRODUCER_METADATA = ("prompt_ids", "prompt_count", "epoch", "split", "activation_tokens_generated", "hook_names")


def _producer(golden: GoldenStore, case: GoldenCase, _tmp: Path) -> None:
    recorded = case.params["config"]
    assert recorded["data"]["prompt_path"] == "inputs/small.jsonl"
    config = {**recorded, "data": {**recorded["data"], "prompt_path": str(case.path("inputs/small.jsonl"))}}
    specs = [
        transformer_block_hook_spec(layer=14, hook_mode="block_output"),
        transformer_block_hook_spec(layer=2, hook_mode="block_output"),
    ]
    calls: dict[str, Any] = {}
    tensors: dict[str, Tensor] = {}
    for label in ("train", "validation"):
        settings = case.params[label]
        producer = MultiPromptActivationProducer(
            config,
            adapter=FakeAdapter(),  # type: ignore[arg-type]
            hook_specs=specs,
            prompt_batch_size=int(case.params["prompt_batch_size"]),
            split=label,  # type: ignore[arg-type]
            seed_offset=int(settings["seed_offset"]),
            shuffle=bool(settings["shuffle"]),
        )
        rows = []
        for call in range(int(settings["calls"])):
            batch = producer()
            rows.append({key: batch.metadata[key] for key in PRODUCER_METADATA})
            tensors[f"{label}.call{call}"] = batch.x[specs[0].name]
        calls[label] = rows
    golden.check(case, tensors, file=TENSORS)
    golden.check(case, calls, file=TABLES)


# ---------------------------------------------------------------------------
# Runner table, coverage guard, and the parametrized test.
# ---------------------------------------------------------------------------

RUNNERS: dict[str, Runner] = {
    "sae/normalizer__*/fit": _normalizer_fit,
    "sae/*__*/forward": _sae_forward,
    "sae/*/init_seed0": _sae_init,
    "sae/factory/configs": _factory_configs,
    "sae/auxk/compute_auxk_loss": _auxk_loss,
    "sae/auxk/dead_feature_tracker": _dead_feature_tracker,
    "sae/jumprelu/ste_functions": _ste_functions,
    "sae/jumprelu/initialize_threshold_for_l0": _threshold_for_l0,
    "train/*/trainer_steps": _trainer_steps,
    "train/multi_sae/synthetic_15_units": _multi_sae,
    "train/checkpoint/*_roundtrip": _checkpoint_roundtrip,
    "train/streams/buffers": _streams,
    "train/bookkeeping/validation_selection_warmup": _bookkeeping,
    "hooks/capture/toy_transformer": _capture,
    "hooks/specs/resolution": _specs,
    "hooks/models/call_kwargs": _call_kwargs,
    "data/prompts/splits_and_sampling": _splits,
    "data/producer/prompt_order_and_generators": _producer,
}


def _runner(case_id: str) -> Runner | None:
    matches = [runner for pattern, runner in RUNNERS.items() if fnmatch.fnmatchcase(case_id, pattern)]
    return matches[0] if len(matches) == 1 else None


def test_every_foundation_case_has_a_runner(golden: GoldenStore) -> None:
    for group, count in GROUPS.items():
        ids = golden.ids(group)
        assert len(ids) == count, (group, len(ids))
        assert [case_id for case_id in ids if _runner(case_id) is None] == [], group
    assert sorted(CASE_IDS) == sorted(case_id for group in GROUPS for case_id in golden.ids(group))


@pytest.mark.parametrize("case_id", CASE_IDS)
def test_foundation_case(golden: GoldenStore, case_id: str, tmp_path: Path) -> None:
    runner = _runner(case_id)
    assert runner is not None, f"no runner for {case_id}"
    runner(golden, golden.case(case_id), tmp_path)
