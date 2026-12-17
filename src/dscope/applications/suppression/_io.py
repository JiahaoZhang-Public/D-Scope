"""Helpers shared by the suppression runner and the style-classifier pipeline: YAML/CSV I/O, batching, generators."""

from __future__ import annotations

import csv
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, TypeVar, cast

import yaml

from dscope.models import VisualModelAdapter, get_visual_adapter

T = TypeVar("T")

# Model-config keys that are generation settings rather than adapter settings.
INFERENCE_KEYS = frozenset(
    {
        "num_inference_steps",
        "guidance_scale",
        "timesteps",
        "sigmas",
        "eta",
        "clean_caption",
        "max_sequence_length",
    }
)


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML mapping."""
    loaded = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise TypeError(f"expected a YAML mapping: {path}")
    return loaded


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    """Write rows with the first row's keys as the header."""
    if not rows:
        raise ValueError(f"cannot write an empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: str | Path) -> list[dict[str, str]]:
    """Read a CSV file into string-valued rows."""
    with Path(path).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def batches(values: Sequence[T], size: int) -> Iterator[Sequence[T]]:
    """Consecutive slices of ``values`` of at most ``size`` items."""
    if size <= 0:
        raise ValueError("batch size must be positive")
    for start in range(0, len(values), size):
        yield values[start : start + size]


def valid_image(path: Path) -> bool:
    """Whether ``path`` is an existing image file larger than 1 KiB (smaller files are treated as truncated)."""
    return path.is_file() and path.stat().st_size > 1024


def close_image(image: Any) -> None:
    """Close a PIL image if it has a ``close`` method."""
    close = getattr(image, "close", None)
    if callable(close):
        close()


def save_jpeg(image: Any, path: Path, quality: int) -> None:
    """Save one generated image as JPEG (no chroma subsampling) and close it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        image.save(path, format="JPEG", quality=quality, subsampling=0)
    finally:
        close_image(image)


def generator_config(
    config: Mapping[str, Any],
    family: str,
    *,
    device: str,
    cache_dir: str | None,
    local_files_only: bool,
) -> tuple[dict[str, Any], dict[str, Any], int]:
    """Split ``config["models"][family]`` into the adapter config, the generation settings and the batch size.

    The adapter config keeps the checkpoint fields and adds ``device``,
    ``cache_dir``, ``local_files_only``, ``load_vae: true`` and
    ``progress_bar: false``; its ``adapter`` key names the registered adapter.
    """
    models = cast(Mapping[str, Mapping[str, Any]], config["models"])
    if family not in models:
        raise ValueError(f"unknown model family: {family}")
    raw = dict(models[family])
    adapter_name = str(raw.pop("adapter"))
    batch_size = int(raw.pop("batch_size"))
    inference = {key: raw.pop(key) for key in tuple(raw) if key in INFERENCE_KEYS}
    raw.update(
        {
            "device": device,
            "cache_dir": cache_dir,
            "local_files_only": local_files_only,
            "load_vae": True,
            "progress_bar": False,
        }
    )
    raw["adapter"] = adapter_name
    return raw, inference, batch_size


def load_generator(
    config: Mapping[str, Any],
    family: str,
    *,
    device: str,
    cache_dir: str | None,
    local_files_only: bool,
) -> tuple[VisualModelAdapter, dict[str, Any], int]:
    """Load the generator adapter for ``family`` and return it with its generation settings and batch size."""
    model_config, inference, batch_size = generator_config(
        config,
        family,
        device=device,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
    )
    adapter = get_visual_adapter(str(model_config.pop("adapter")))
    adapter.load(model_config)
    return adapter, inference, batch_size
