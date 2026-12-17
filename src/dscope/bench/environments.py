"""Benchmark model environments: loading the adapter of an environment and the run-config environments.

The benchmark protocol lists its revision-locked generators under
``model_environments``; ``dscope.models.environment.resolve_environment`` turns
one entry into a :class:`~dscope.models.environment.ModelEnvironment`.

A run config (the Fig. 1 teaser, ``configs/paper/teaser/run.yaml``) instead
names one protocol environment per family and overrides its inference
schedule and batch size; :func:`resolve_run_environment` resolves it. Its
``environment_id`` is ``run1_<family>``, the identifier recorded in the
residual-RMS calibration records of that run (kept unchanged so that they load).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import Any

from dscope.models import VisualModelAdapter, get_visual_adapter
from dscope.models.environment import ModelEnvironment, resolve_environment

__all__ = ["load_adapter", "resolve_run_environment"]


def load_adapter(environment: ModelEnvironment) -> VisualModelAdapter:
    """Construct and load the visual adapter of ``environment``."""
    adapter = get_visual_adapter(environment.adapter_name)
    adapter.load(environment.model_config)
    return adapter


def resolve_run_environment(
    protocol: Mapping[str, Any],
    run_config: Mapping[str, Any],
    family: str,
    *,
    device: str,
    cache_dir: str | None,
    local_files_only: bool,
    load_vae: bool,
) -> ModelEnvironment:
    """Resolve a run-config model while retaining the registered adapter identity."""
    run_environment = run_config["environments"][family]
    base = resolve_environment(
        protocol,
        str(run_environment["protocol_environment"]),
        device=device,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
    )
    inference: dict[str, Any] = {
        "num_inference_steps": int(run_environment["inference_steps"]),
        "guidance_scale": float(run_environment["guidance_scale"]),
    }
    if run_environment.get("timesteps") is not None:
        inference["timesteps"] = [int(value) for value in run_environment["timesteps"]]
    for key in ("clean_caption", "use_resolution_binning"):
        if run_environment.get(key) is not None:
            inference[key] = run_environment[key]
    return replace(
        base,
        environment_id=f"run1_{family}",
        model_config={**base.model_config, "load_vae": load_vae},
        inference=inference,
        fixed_batch_size=int(run_environment.get("fixed_batch_size", base.fixed_batch_size)),
    )
