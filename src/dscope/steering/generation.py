"""Steered generation of one fixed-shape batch at relative-L2 strength ``rho * R(t)`` (paper Sec. 3.3).

Shared by ``dscope bench generate`` (the SAE-feature and Oracle Dense
conditions) and the paper mode of ``dscope steer``, so that a benchmark case
steered by either goes through the same hook registration, the same
classifier-free-guidance expansion, the same per-row seeding and the same
per-step checks:

- :func:`expand_cfg` repeats per-row values for both halves of a CFG batch.
- :func:`run_hooked_generation` registers one intervention hook (built by a
  hook factory) and an invocation counter on the steered block, generates PIL
  images from ``torch.Generator(device).manual_seed(seed)`` noise per row,
  checks one hook call and one relative-L2 report per inference step, and
  summarizes the reports per row (:func:`dscope.steering.calibration.relative_l2_rows`).
- :func:`generate_relative_l2_decoder_batch` is that generation with SAE
  decoder directions (:func:`dscope.steering.strength.register_relative_l2_decoder_direction_hook`).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import torch
from torch import Tensor
from torch.utils.hooks import RemovableHandle

from dscope.hooks import HookSpec
from dscope.models import VisualModelAdapter
from dscope.sae.normalize import ActivationNormalizer
from dscope.steering.calibration import GenerationEnvironment, relative_l2_rows, seeded_generators
from dscope.steering.hooks import HookInvocationCounter, register_hook_invocation_counter
from dscope.steering.strength import RelativeL2ScaleReport, register_relative_l2_decoder_direction_hook

__all__ = [
    "HookFactory",
    "ScaleReports",
    "adapter_images",
    "expand_cfg",
    "generate_composed_batch",
    "generate_relative_l2_decoder_batch",
    "run_hooked_generation",
]

# Per-step relative-L2 reports of one generation, one tuple of rows per hook invocation.
ScaleReports = list[tuple[RelativeL2ScaleReport, ...]]
# Registers the intervention hook (appending to the reports list) and returns its spec and handle.
HookFactory = Callable[[ScaleReports], tuple[HookSpec, RemovableHandle]]


def expand_cfg(tensor: Tensor, environment: GenerationEnvironment) -> Tensor:
    """Repeat per-row values for both halves of a classifier-free-guidance batch."""
    return torch.cat([tensor, tensor], dim=0) if environment.uses_cfg else tensor


def adapter_images(output: object, expected: int) -> list[Any]:
    """Return the images of an adapter generation result, checking their number."""
    value = getattr(output, "value", None)
    if not isinstance(value, list) or len(value) != expected:
        raise TypeError(f"adapter must return {expected} images")
    return value


def run_hooked_generation(
    adapter: VisualModelAdapter,
    environment: GenerationEnvironment,
    *,
    prompts: Sequence[str],
    seeds: Sequence[int],
    hook_factory: HookFactory,
) -> tuple[list[Any], list[dict[str, Any]]]:
    """Generate ``prompts`` (one seed per row) with the hook of ``hook_factory``; return images and row summaries."""
    reports: ScaleReports = []
    spec, handle = hook_factory(reports)
    counter = HookInvocationCounter(expected=int(environment.inference["num_inference_steps"]))
    counter_handle = register_hook_invocation_counter(adapter.visual_transformer(), spec, counter=counter)
    try:
        output = adapter.generate_images(
            list(prompts),
            environment.inference,
            generator=seeded_generators(adapter.device, seeds),
            output_type="pil",
        )
    finally:
        handle.remove()
        counter_handle.remove()
    counter.validate()
    if len(reports) != counter.expected:
        raise RuntimeError("intervention report count does not match inference steps")
    scales = relative_l2_rows(reports, batch_size=len(prompts), environment=environment)
    return adapter_images(output, len(prompts)), scales


def generate_composed_batch(
    adapter: VisualModelAdapter,
    environment: GenerationEnvironment,
    spec: HookSpec,
    *,
    prompts: Sequence[str],
    seeds: Sequence[int],
    edits: Sequence[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    normalizer: ActivationNormalizer,
    reference_l2: Sequence[float],
) -> list[Any]:
    """Apply one masked decoder direction per edit, in order, at every step."""
    reports: list[ScaleReports] = [[] for _ in edits]
    root = adapter.visual_transformer()
    handles = [
        register_relative_l2_decoder_direction_hook(
            root,
            spec,
            direction=expand_cfg(directions, environment),
            normalizer=normalizer,
            token_masks=expand_cfg(masks, environment),
            rho=expand_cfg(rho, environment),
            reference_l2=reference_l2,
            reports=reports[k],
        )
        for k, (directions, masks, rho) in enumerate(edits)
    ]
    counter = HookInvocationCounter(expected=int(environment.inference["num_inference_steps"]))
    handles.append(register_hook_invocation_counter(root, spec, counter=counter))
    try:
        output = adapter.generate_images(
            list(prompts), environment.inference, generator=seeded_generators(adapter.device, seeds), output_type="pil"
        )
    finally:
        for handle in handles:
            handle.remove()
    counter.validate()
    for edit_reports in reports:
        assert len(edit_reports) == counter.expected
        rows = relative_l2_rows(edit_reports, batch_size=len(prompts), environment=environment)
        assert all(float(row["relative_l2_error_max"]) < 0.02 for row in rows)
    return adapter_images(output, len(prompts))


def generate_relative_l2_decoder_batch(
    adapter: VisualModelAdapter,
    environment: GenerationEnvironment,
    spec: HookSpec,
    *,
    prompts: Sequence[str],
    seeds: Sequence[int],
    directions: Tensor,
    normalizer: ActivationNormalizer,
    token_masks: Tensor,
    rho: Tensor,
    reference_l2: Sequence[float],
) -> tuple[list[Any], list[dict[str, Any]]]:
    """Generate one batch with each row's SAE decoder direction added inside its token mask at ``rho * R(t)``.

    ``directions`` (``[rows, hidden]``, SAE space), ``token_masks``
    (``[rows, tokens]``) and ``rho`` (``[rows]``, zero leaves a row unsteered)
    are per conditional row; ``reference_l2`` is ``R(t)``, one value per
    inference step. Returns the images and the per-row relative-L2 summaries.
    """
    expanded_masks = expand_cfg(token_masks, environment)
    expanded_directions = expand_cfg(directions, environment)
    expanded_rho = expand_cfg(rho, environment)

    def hook_factory(reports: ScaleReports) -> tuple[HookSpec, RemovableHandle]:
        handle = register_relative_l2_decoder_direction_hook(
            adapter.visual_transformer(),
            spec,
            direction=expanded_directions,
            normalizer=normalizer,
            token_masks=expanded_masks,
            rho=expanded_rho,
            reference_l2=reference_l2,
            reports=reports,
        )
        return spec, handle

    return run_hooked_generation(adapter, environment, prompts=prompts, seeds=seeds, hook_factory=hook_factory)
