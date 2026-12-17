"""Decoder-direction generation with exact zero deltas outside prescribed calls."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
from torch import Tensor
from torch.utils.hooks import RemovableHandle

from dscope.hooks import HookSpec
from dscope.hooks.resolver import resolve_module_path
from dscope.models import VisualModelAdapter
from dscope.models.environment import ModelEnvironment
from dscope.sae.normalize import ActivationNormalizer
from dscope.steering.generation import ScaleReports, expand_cfg, run_hooked_generation
from dscope.steering.strength import _edit_output, build_batched_relative_l2_decoder_delta


def generate_timed(
    adapter: VisualModelAdapter,
    environment: ModelEnvironment,
    *,
    prompts: Sequence[str],
    seeds: Sequence[int],
    directions: Tensor,
    normalizer: ActivationNormalizer,
    token_masks: Tensor,
    rho: Tensor,
    reference_l2: Sequence[float],
    active_steps: set[int],
) -> tuple[list[Any], list[dict[str, Any]]]:
    spec = adapter.resolve_visual_hook(14, "block_output")
    masks = expand_cfg(token_masks, environment)
    direction = expand_cfg(directions, environment)
    strengths = expand_cfg(rho, environment)

    def factory(reports: ScaleReports) -> tuple[HookSpec, RemovableHandle]:
        step = 0

        def edit(value: Tensor) -> Tensor:
            nonlocal step
            active = step in active_steps
            delta, report = build_batched_relative_l2_decoder_delta(
                value,
                direction=direction,
                normalizer=normalizer,
                token_masks=masks,
                rho=strengths if active else torch.zeros_like(strengths),
                reference_l2=reference_l2[step],
            )
            if not active and bool(delta.any()):
                raise RuntimeError("Nonzero intervention outside the timing window")
            reports.append(report)
            step += 1
            return value + delta

        def hook(_module: Any, _inputs: Any, output: object) -> object:
            return _edit_output(output, spec, edit)

        handle = resolve_module_path(adapter.visual_transformer(), spec.module_path).register_forward_hook(hook)
        return spec, handle

    return run_hooked_generation(adapter, environment, prompts=prompts, seeds=seeds, hook_factory=factory)
