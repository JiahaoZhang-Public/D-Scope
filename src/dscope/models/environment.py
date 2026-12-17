"""Model environments: a revision-locked diffusion model plus its inference schedule.

A protocol YAML lists ``model_environments`` (adapter, checkpoint, revision,
steps, guidance, token grid, fixed batch size); ``resolve_environment`` turns
one entry into the adapter configuration and inference arguments. The feature
evidence activation cache (``dscope.evidence.cache``) and the benchmark
generation both generate from an environment.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

__all__ = ["ModelEnvironment", "load_yaml_mapping", "resolve_environment"]


def load_yaml_mapping(path: str | Path) -> dict[str, Any]:
    """Load a YAML mapping with a stable type error."""
    loaded = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise TypeError(f"expected a YAML mapping: {path}")
    return loaded


@dataclass(frozen=True)
class ModelEnvironment:
    """One revision-locked generator and inference schedule."""

    environment_id: str
    family: str
    adapter_name: str
    model_config: dict[str, Any]
    inference: dict[str, Any]
    fixed_batch_size: int
    token_grid: tuple[int, int]

    @property
    def uses_cfg(self) -> bool:
        """Whether generation doubles the batch for classifier-free guidance (never for SANA-Sprint)."""
        if self.adapter_name == "sana_sprint":
            return False
        return float(self.inference["guidance_scale"]) > 1.0

    @property
    def token_count(self) -> int:
        """Number of visual tokens per image."""
        return self.token_grid[0] * self.token_grid[1]


def resolve_environment(
    protocol: Mapping[str, Any],
    environment_id: str,
    *,
    device: str,
    cache_dir: str | None,
    local_files_only: bool,
) -> ModelEnvironment:
    """Resolve one portable model environment into adapter configuration."""
    environments = protocol.get("model_environments")
    if not isinstance(environments, Sequence):
        raise TypeError("model_environments must be a sequence")
    matches = [value for value in environments if isinstance(value, Mapping) and value.get("id") == environment_id]
    if len(matches) != 1:
        raise ValueError(f"expected exactly one model environment {environment_id!r}")
    raw = matches[0]
    model_config: dict[str, Any] = {
        "type": str(raw["adapter"]),
        "checkpoint": str(raw["checkpoint"]),
        "revision": str(raw["revision"]),
        "dtype": "bf16",
        "resolution": 1024,
        "device": device,
        "cache_dir": cache_dir,
        "local_files_only": local_files_only,
        "progress_bar": False,
    }
    for key in ("base_checkpoint", "base_revision"):
        if raw.get(key) is not None:
            model_config[key] = str(raw[key])
    token_grid = tuple(int(value) for value in raw["token_grid"])
    if len(token_grid) != 2 or min(token_grid) <= 0:
        raise ValueError("token_grid must contain two positive integers")
    inference: dict[str, Any] = {
        "num_inference_steps": int(raw["inference_steps"]),
        "guidance_scale": float(raw["guidance_scale"]),
    }
    for key in (
        "timesteps",
        "sigmas",
        "eta",
        "clean_caption",
        "use_resolution_binning",
        "max_timesteps",
        "intermediate_timesteps",
    ):
        value = raw.get(key)
        if value == "required":
            raise ValueError(f"model environment {environment_id!r} has unresolved {key}")
        if value is not None:
            inference[key] = value
    return ModelEnvironment(
        environment_id=environment_id,
        family=str(raw["family"]),
        adapter_name=str(raw["adapter"]),
        model_config=model_config,
        inference=inference,
        fixed_batch_size=int(raw["fixed_batch_size"]),
        token_grid=(token_grid[0], token_grid[1]),
    )
