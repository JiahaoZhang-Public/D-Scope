"""Weights & Biases integration helpers.

``wandb`` is an optional extra (``d-scope[wandb]``) and is imported only when a
config sets ``wandb.enabled: true``. Logging never changes a computed value.
Runs call :func:`require_wandb` before they load models, so a missing package
or an invalid ``wandb`` block fails before any expensive work;
:func:`init_wandb` then starts the run.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal, cast

__all__ = ["DEFAULT_WANDB_PROJECT", "NullWandbRun", "init_wandb", "require_wandb"]

# W&B project of a run whose ``wandb`` block names none.
DEFAULT_WANDB_PROJECT = "d-scope"

_WandbMode = Literal["online", "offline", "disabled", "shared"]


class NullWandbRun:
    """No-op W&B run used when logging is disabled."""

    def log(self, _metrics: dict[str, Any], *, step: int | None = None) -> None:
        """Ignore metrics."""
        _ = step

    def define_metric(self, _name: str, **_kwargs: Any) -> None:
        """Ignore metric schema declarations."""

    def finish(self) -> None:
        """No-op finish."""


def _enabled_wandb_config(config: Mapping[str, Any]) -> dict[str, Any] | None:
    """Return the ``wandb`` block when logging is enabled, else ``None``."""
    wandb_config = config.get("wandb", {})
    if not isinstance(wandb_config, dict) or not wandb_config.get("enabled", False):
        return None
    return wandb_config


def _import_wandb() -> Any:
    try:
        import wandb
    except ImportError as error:
        raise ImportError(
            "wandb.enabled is true but the `wandb` package is not installed; "
            "install it with `pip install 'd-scope[wandb]'` or set wandb.enabled: false"
        ) from error
    return wandb


def _wandb_mode(wandb_config: Mapping[str, Any]) -> _WandbMode:
    mode_value = str(wandb_config.get("mode", "online"))
    if mode_value not in {"online", "offline", "disabled", "shared"}:
        raise ValueError(f"unsupported wandb.mode: {mode_value}")
    return cast(_WandbMode, mode_value)


def _wandb_settings(wandb_config: Mapping[str, Any]) -> dict[str, Any] | None:
    raw_settings = wandb_config.get("settings")
    if raw_settings is None:
        return None
    if not isinstance(raw_settings, dict):
        raise TypeError("wandb.settings must be a mapping")
    return raw_settings


def require_wandb(config: Mapping[str, Any]) -> None:
    """Fail fast when ``wandb.enabled`` is set but W&B cannot run.

    Performs the checks of :func:`init_wandb` that need no run (the package
    import, ``wandb.mode`` and ``wandb.settings``) without starting one; does
    nothing when logging is disabled.
    """
    wandb_config = _enabled_wandb_config(config)
    if wandb_config is None:
        return
    _import_wandb()
    _wandb_mode(wandb_config)
    _wandb_settings(wandb_config)


def init_wandb(config: dict[str, Any], *, run_dir: str | Path) -> Any:
    """Initialize W&B according to config without storing credentials."""
    wandb_config = _enabled_wandb_config(config)
    if wandb_config is None:
        return NullWandbRun()
    wandb = _import_wandb()
    mode = _wandb_mode(wandb_config)
    api_key = os.environ.get("WANDB_API_KEY")
    if api_key and mode not in {"offline", "disabled"}:
        wandb.login(key=api_key, relogin=True)
    raw_settings = _wandb_settings(wandb_config)
    settings = None if raw_settings is None else wandb.Settings(**raw_settings)
    run = wandb.init(
        project=wandb_config.get("project", DEFAULT_WANDB_PROJECT),
        entity=wandb_config.get("entity"),
        name=wandb_config.get("run_name"),
        mode=mode,
        id=wandb_config.get("id"),
        resume=wandb_config.get("resume"),
        group=wandb_config.get("group"),
        job_type=wandb_config.get("job_type"),
        tags=wandb_config.get("tags"),
        settings=settings,
        dir=str(run_dir),
        config=config,
    )
    return run if run is not None else NullWandbRun()
