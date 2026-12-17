"""Toy recipes and fakes shared by the foundation golden tests (``sae``, ``train``, ``hooks``, ``data``, ``hub``).

Everything here re-implements the generator's specification verbatim (golden
README, "Shared toy recipes" and "Fakes"). A calibrated toy unit is rebuilt
along the generator's own path (pre-fitted normalizer, ``torch.manual_seed(0)``,
``SAETrainer``, calibration) and then takes the parameters and normalizer
tensors stored as case inputs, so each check starts from the fixture's bits and
not from this machine's random-number stream.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
from golden_evidence_support import D_IN, EXPANSION, JUMPRELU_INITIAL_L0, NORMALIZATIONS, TOP_K, strip_volatile
from torch import Tensor, nn

from dscope.sae.normalize import ActivationNormalizer, NormalizerConfig, uses_raw_activation_space
from dscope.train.trainer import SAETrainer, SAETrainerConfig

FAMILIES = ("topk", "jumprelu", "vanilla_l1")
L1_COEFFICIENT = 3e-3
JUMPRELU_COEFFICIENT = 1e-3
SPARSITY_WARMUP_STEPS = 4


def trainer_config_kwargs(
    family: str, norm_id: str, *, lr: float = 1e-3, examples_until_dead: int = 256
) -> dict[str, Any]:
    """``SAETrainerConfig`` kwargs of an E102 unit at toy scale (the generator's ``trainer_config_kwargs``)."""
    norm_type, center = NORMALIZATIONS[norm_id]
    coefficient = {"topk": 0.0, "jumprelu": JUMPRELU_COEFFICIENT, "vanilla_l1": L1_COEFFICIENT}[family]
    return {
        "input_dim": D_IN,
        "sae_type": family,
        "expansion_factor": EXPANSION,
        "top_k": TOP_K,
        "auxk_coef": 1.0 / 32.0 if family == "topk" else 0.0,
        "sparsity_coefficient": coefficient,
        "sparsity_warmup_steps": SPARSITY_WARMUP_STEPS,
        "jumprelu_initial_threshold": 1e-3,
        "jumprelu_bandwidth": 1e-3,
        "jumprelu_initial_l0": JUMPRELU_INITIAL_L0 if family == "jumprelu" else None,
        "jumprelu_threshold_calibration_tokens": 4096,
        "examples_until_dead": examples_until_dead,
        "lr": lr,
        "decoder_unit_norm": True,
        "normalization_type": norm_type,
        "normalization_center": center,
        "geometric_median_max_iter": 128,
        "geometric_median_tol": 1e-5,
        "compute_dtype": "fp32",
        "optimizer_fused": False,
        "device": "cpu",
    }


def prefixed(tensors: Mapping[str, Tensor], prefix: str) -> dict[str, Tensor]:
    """The entries of ``tensors`` whose name starts with ``prefix``, with the prefix removed."""
    return {key[len(prefix) :]: value for key, value in tensors.items() if key.startswith(prefix)}


def fit_normalizer(norm_id: str, x_cal: Tensor) -> ActivationNormalizer:
    """Fit the toy normalizer ``norm_id`` on ``x_cal`` (the generator's ``fitted_normalizer``)."""
    norm_type, center = NORMALIZATIONS[norm_id]
    normalizer = ActivationNormalizer(NormalizerConfig(type=norm_type, center=center))  # type: ignore[arg-type]
    normalizer.fit(x_cal.float())
    return normalizer


def stored_normalizer(
    norm_id: str, tensors: Mapping[str, Tensor], x_cal: Tensor, *, prefix: str = "normalizer."
) -> ActivationNormalizer:
    """The fitted toy normalizer holding the stored ``{prefix}*`` tensors.

    The non-tensor state (``n_samples``, ``outlier_severity_gamma``) comes from
    a refit on the stored ``x_cal``, which must reproduce the stored tensors
    within the float32 tolerance.
    """
    fitted = fit_normalizer(norm_id, x_cal)
    stored = prefixed(tensors, prefix)
    assert stored, f"no {prefix}* tensors among the inputs"
    for key, value in stored.items():
        torch.testing.assert_close(getattr(fitted, key), value, atol=1e-5, rtol=1e-5, msg=lambda m, k=key: f"{k}: {m}")
    return ActivationNormalizer.from_state_dict({**fitted.state_dict(), **stored})


def toy_trainer(
    inputs: Mapping[str, Tensor],
    family: str,
    norm_id: str,
    *,
    x_cal: Tensor | None = None,
    params_prefix: str = "init.",
    normalizer_prefix: str = "normalizer.",
    **overrides: Any,
) -> SAETrainer:
    """A calibrated toy unit built like the generator's ``build_toy_unit``, holding the stored parameters.

    The trainer is built and calibrated on ``x_cal`` (default: the stored
    ``x_cal`` input) exactly as the generator did; the SAE then loads the
    stored ``{params_prefix}*`` parameters, which are that calibrated state.
    """
    x_cal = inputs["x_cal"] if x_cal is None else x_cal
    normalizer = stored_normalizer(norm_id, inputs, x_cal, prefix=normalizer_prefix)
    torch.manual_seed(0)
    kwargs = trainer_config_kwargs(family, norm_id)
    kwargs.update(overrides)
    trainer = SAETrainer(SAETrainerConfig(**kwargs), normalizer=normalizer)
    trainer.initialize_sae_from_calibration(x_cal)
    trainer.sae.load_state_dict(prefixed(inputs, params_prefix))
    return trainer


def model_space(normalizer: ActivationNormalizer, raw: Tensor) -> Tensor:
    """The tensor the SAE reconstructs: raw activations or their normalized form."""
    raw = raw.float()
    return raw if uses_raw_activation_space(normalizer.config.type) else normalizer.transform(raw)


def parameters(module: nn.Module, prefix: str = "") -> dict[str, Tensor]:
    """Detached copies of ``module.state_dict()`` under ``prefix``."""
    return {f"{prefix}{name}": value.detach().clone() for name, value in module.state_dict().items()}


def normalizer_tensors(normalizer: ActivationNormalizer, prefix: str) -> dict[str, Tensor]:
    """The tensor entries of the normalizer state under ``prefix``."""
    return {f"{prefix}{key}": value for key, value in normalizer.state_dict().items() if isinstance(value, Tensor)}


def normalizer_scalars(normalizer: ActivationNormalizer) -> dict[str, Any]:
    """The non-tensor entries of the normalizer state."""
    return {key: value for key, value in normalizer.state_dict().items() if not isinstance(value, Tensor)}


def topk_margin(values: Tensor, k: int) -> float:
    """Smallest gap between the k-th and (k+1)-th largest value of a row (the generator's TopK guard)."""
    ordered = values.detach().float().sort(dim=-1, descending=True).values
    return float((ordered[..., k - 1] - ordered[..., k]).min())


def threshold_margin(values: Tensor, threshold: Tensor | float) -> float:
    """Smallest distance of a value to its threshold (the generator's JumpReLU guard)."""
    return float((values.detach().float() - torch.as_tensor(threshold).float()).abs().min())


def dit_like_activations(tokens: int, dim: int, *, seed: int) -> Tensor:
    """Residual-stream-like float32 activations: nonzero mean, anisotropic scale, two massive dimensions."""
    generator = torch.Generator().manual_seed(seed)
    mean = torch.randn(dim, generator=generator) * 2.0
    scale = torch.rand(dim, generator=generator) * 1.5 + 0.25
    x = torch.randn(tokens, dim, generator=generator) * scale + mean
    x[:, 0] += 25.0
    x[:, 1] -= 12.0
    return x.float()


class ListStream:
    """Serve pre-generated batches in order through the activation-stream protocol."""

    def __init__(self, batches: list[Tensor]) -> None:
        self.batches = batches
        self.index = 0

    def next_batch(self, batch_size_tokens: int) -> dict[str, Any]:
        batch = self.batches[self.index % len(self.batches)]
        self.index += 1
        if batch.shape[0] != batch_size_tokens:
            raise ValueError("unexpected batch size")
        return {"x": batch, "metadata": {"source": "golden_list_stream"}}


def checkpoint_layout(raw: dict[str, Any]) -> dict[str, Any]:
    """Structure of a ``format_version`` 2 checkpoint dict, tensors described by shape and dtype."""

    def describe(value: Any) -> Any:
        if isinstance(value, Tensor):
            return {"tensor": list(value.shape), "dtype": str(value.dtype)}
        if isinstance(value, dict):
            return {str(key): describe(item) for key, item in value.items()}
        if isinstance(value, list | tuple):
            return [describe(item) for item in value]
        return value

    optimizer = raw.get("optimizer_state")
    return {
        "top_level_keys": sorted(raw),
        "format_version": raw["format_version"],
        "sae_config": raw["sae_config"],
        "sae_state_dict": describe(dict(raw["sae_state_dict"])),
        "normalizer": describe(raw["normalizer"]),
        "metadata_keys": sorted(raw["metadata"]),
        "metadata": strip_volatile({k: v for k, v in raw["metadata"].items() if k != "normalizer_state_sha256"}),
        "trainer_state_keys": sorted(raw["trainer_state"]),
        "dead_tracker": describe(raw["trainer_state"].get("dead_tracker")),
        "optimizer_state": None
        if optimizer is None
        else {
            "param_groups": describe(optimizer["param_groups"]),
            "state_keys": sorted(str(key) for key in optimizer["state"]),
            "state_entry": describe(next(iter(optimizer["state"].values()))) if optimizer["state"] else None,
        },
    }


class ToyBlock(nn.Module):
    """``x + tanh(W x + b)``; optionally returns ``(x, None)`` to exercise tuple hook outputs."""

    def __init__(self, hidden: int, *, tuple_output: bool = False) -> None:
        super().__init__()
        self.proj = nn.Linear(hidden, hidden)
        self.tuple_output = tuple_output

    def forward(self, x: Tensor) -> Any:
        y = x + torch.tanh(self.proj(x))
        return (y, None) if self.tuple_output else y


class ToyTransformer(nn.Module):
    """Three ToyBlocks under ``transformer_blocks``; block 1 returns a tuple when ``tuple_block`` is set."""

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


def jsonable(value: Any) -> Any:
    """Plain JSON data the way the generator serialized values (its ``to_jsonable``)."""
    if isinstance(value, Tensor):
        return jsonable(value.detach().cpu().tolist())
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, np.generic):
        return jsonable(value.item())
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {field.name: jsonable(getattr(value, field.name)) for field in dataclasses.fields(value)}
    if isinstance(value, Mapping):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, set | frozenset):
        return sorted(jsonable(item) for item in value)
    if isinstance(value, list | tuple):
        return [jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, torch.dtype):
        return str(value)
    if isinstance(value, bool | int | float | str) or value is None:
        return value
    raise TypeError(f"cannot serialize {type(value).__name__} to golden JSON")
