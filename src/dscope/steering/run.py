"""Single-feature steering runs behind ``dscope steer``: baseline and steered images for one SAE feature.

**Paper mode** (:func:`run_relative_l2_steering`, ``dscope steer --rho``): the
steering of the paper (Sec. 3.3). The feature is given by its ID or retrieved
for a text query (direct or contrastive, ``dscope.retrieval``) from a feature
index bound to the checkpoint. At every denoising step its decoder direction,
mapped to raw residual space, is added to every token inside the region mask
(``--mask``; the whole image without one) with L2 norm ``rho * R(t)``, ``R(t)``
being the per-step residual RMS of a calibration record (``dscope bench
calibrate``). Generation uses a revision-locked model environment of a
benchmark protocol and the environment's fixed batch shape, one
``manual_seed(seed)`` generator per row, and the same batch function as
``dscope bench generate`` (:func:`dscope.steering.generation.generate_relative_l2_decoder_batch`),
so a benchmark case steered here gets the benchmark's intervention.

**Legacy mode** (:func:`run_decoder_direction_steering`, ``dscope steer
--alpha``): the fixed-strength command of the legacy implementation. For each
``alpha`` a forward hook adds ``alpha * d`` (optionally rescaled by a
checkpoint activation statistic, ``--alpha-scale``) to every visual token of
the hooked block output, with one generator for the whole prompt batch. This is
not the paper's strength definition.

Both write images, ``manifest.jsonl`` and ``summary.json`` to the run
directory (the legacy mode also the merged config).
"""

from __future__ import annotations

import json
import math
import re
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import torch
from PIL import Image
from torch import Tensor

from dscope.hooks import HookSpec, load_hook_specs
from dscope.hub.digest import sha256_file
from dscope.index.index import FeatureIndex
from dscope.models import VisualModelAdapter, get_visual_adapter
from dscope.models.environment import ModelEnvironment
from dscope.retrieval.match import retrieve_embedding
from dscope.retrieval.query import ConceptQuery, RetrievalStrategy, feature_query, feature_query_embeddings
from dscope.retrieval.text import SiglipTextEncoder
from dscope.runtime import git_commit
from dscope.sae.checkpoint import CheckpointBundle, load_checkpoint, resolve_checkpoint_path
from dscope.sae.normalize import uses_raw_activation_space
from dscope.steering.calibration import seeded_generators, validate_relative_l2_schedule
from dscope.steering.generation import adapter_images, generate_relative_l2_decoder_batch
from dscope.steering.hooks import register_transport_direction_hook
from dscope.steering.masks import mask_image_to_token_mask
from dscope.train.io import persist_run_config, write_json, write_jsonl

__all__ = [
    "ALPHA_SCALES",
    "FeatureQuery",
    "compact_trainer_state",
    "decoder_direction_for_feature",
    "generate_images",
    "json_safe",
    "load_prompt_file",
    "resolve_alpha_scale_value",
    "resolve_hook_spec",
    "resolve_prompts",
    "run_decoder_direction_steering",
    "run_relative_l2_steering",
    "sanitize_alpha",
    "save_images",
    "scale_alphas",
]

ALPHA_SCALES = {
    "raw": None,
    "activation_std_norm": "activation_std_norm",
    "std_norm": "activation_std_norm",
    "activation_mean_norm": "activation_mean_norm",
    "mean_norm": "activation_mean_norm",
    "activation_center_norm": "activation_center_norm",
    "center_norm": "activation_center_norm",
}


def load_prompt_file(path: str | Path) -> list[str]:
    """Load prompts from a plain text file or JSONL rows with a `prompt` key."""
    prompts: list[str] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            if stripped.startswith("{"):
                row = json.loads(stripped)
                if not isinstance(row, dict) or "prompt" not in row:
                    raise ValueError(f"JSON prompt row must contain a prompt key on line {line_number}: {path}")
                prompts.append(str(row["prompt"]))
            else:
                prompts.append(stripped)
    if not prompts:
        raise ValueError(f"prompt file contains no prompts: {path}")
    return prompts


def resolve_prompts(*, inline_prompts: Sequence[str] | None, prompt_file: str | None) -> list[str]:
    """Resolve CLI prompt inputs."""
    prompts: list[str] = []
    if inline_prompts:
        prompts.extend(str(prompt) for prompt in inline_prompts)
    if prompt_file is not None:
        prompts.extend(load_prompt_file(prompt_file))
    if not prompts:
        raise ValueError("provide at least one --prompt or --prompt-file")
    return prompts


def resolve_hook_spec(
    config: dict[str, Any],
    *,
    layer: int | None,
    hook_name: str | None,
) -> HookSpec:
    """Resolve the single activation hook to edit."""
    activation_config = config.get("activation", {})
    resolved_layer = (
        int(layer)
        if layer is not None
        else (int(activation_config["layer"]) if activation_config.get("layer") is not None else None)
    )
    specs = load_hook_specs(
        activation_config["hooks"],
        layer=resolved_layer,
    )
    preferred_name = hook_name
    if preferred_name is None and layer is None:
        preferred_name = activation_config.get("hook_name")
    if preferred_name is not None:
        matches = [spec for spec in specs if spec.name == preferred_name]
        if not matches:
            available = ", ".join(spec.name for spec in specs)
            raise ValueError(f"hook {preferred_name!r} not found; available hooks: {available}")
        spec = matches[0]
    elif len(specs) == 1:
        spec = specs[0]
    else:
        available = ", ".join(spec.name for spec in specs)
        raise ValueError(f"multiple hooks available; pass --hook-name ({available})")
    if spec.io != "output":
        raise ValueError("decoder-direction steering currently supports output hooks only")
    return spec


def decoder_direction_for_feature(
    checkpoint_path: str | Path,
    *,
    feature_id: int,
    allow_normalized_direction: bool = False,
) -> tuple[Tensor, dict[str, Any], dict[str, Any]]:
    """Load a checkpoint and return one decoder direction plus metadata."""
    bundle = load_checkpoint(checkpoint_path, map_location="cpu")
    n_features = bundle.sae.config.n_features
    if not 0 <= feature_id < n_features:
        raise ValueError(f"feature must be in [0, {n_features})")
    if not allow_normalized_direction and not uses_raw_activation_space(bundle.normalizer.config.type):
        raise ValueError(
            "checkpoint decoder directions are in normalized activation space; "
            "pass --allow-normalized-direction to apply them directly to model activations"
        )
    directions = bundle.sae.decoder_directions()
    return (
        directions[feature_id].detach().float(),
        bundle.metadata,
        bundle.trainer_state,
    )


def resolve_alpha_scale_value(
    checkpoint_metadata: Mapping[str, Any],
    *,
    alpha_scale: str,
) -> float:
    """Resolve a named steering scale from checkpoint activation statistics."""
    if alpha_scale not in ALPHA_SCALES:
        available = ", ".join(sorted(ALPHA_SCALES))
        raise ValueError(f"unsupported alpha scale {alpha_scale!r}; available: {available}")
    statistic_key = ALPHA_SCALES[alpha_scale]
    if statistic_key is None:
        return 1.0
    statistics = checkpoint_metadata.get("input_statistics", {})
    if not isinstance(statistics, Mapping):
        statistics = {}
    value = statistics.get(statistic_key, checkpoint_metadata.get(statistic_key))
    if value is None:
        raise ValueError(
            f"checkpoint metadata does not contain {statistic_key!r}; "
            "use --alpha-scale raw or a checkpoint with input statistics"
        )
    scale_value = float(value)
    if scale_value <= 0:
        raise ValueError(f"alpha scale {alpha_scale!r} must be positive, got {scale_value}")
    return scale_value


def scale_alphas(
    alphas: Sequence[float],
    checkpoint_metadata: Mapping[str, Any],
    *,
    alpha_scale: str,
) -> tuple[list[float], float]:
    """Convert user-facing alphas into raw activation-space alphas."""
    scale_value = resolve_alpha_scale_value(checkpoint_metadata, alpha_scale=alpha_scale)
    return [float(alpha) * scale_value for alpha in alphas], scale_value


def sanitize_alpha(alpha: float) -> str:
    """Return a stable filesystem token for an alpha value."""
    text = f"{alpha:g}"
    text = text.replace("-", "neg_").replace("+", "")
    text = text.replace(".", "p")
    return re.sub(r"[^A-Za-z0-9_]+", "_", text)


def save_images(
    images: Sequence[Any],
    *,
    output_dir: Path,
    prefix: str,
    prompts: Sequence[str],
    seed: int,
    image_format: str,
    alpha: float | None = None,
    requested_alpha: float | None = None,
    alpha_scale: str = "raw",
    alpha_scale_value: float = 1.0,
) -> list[dict[str, Any]]:
    """Save PIL-like images and return manifest rows."""
    output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    extension = image_format.lower()
    pil_format = "JPEG" if extension in {"jpg", "jpeg"} else extension.upper()
    for index, image in enumerate(images):
        path = output_dir / f"{prefix}_{index:06d}.{extension}"
        image.save(path, format=pil_format)
        rows.append(
            {
                "kind": "baseline" if alpha is None else "steered",
                "alpha": alpha,
                "requested_alpha": requested_alpha,
                "alpha_scale": alpha_scale,
                "alpha_scale_value": alpha_scale_value,
                "prompt_index": index,
                "prompt": prompts[index],
                "seed": seed,
                "path": str(path),
            }
        )
    return rows


def json_safe(value: Any) -> Any:
    """Return a JSON-serializable representation for run summaries."""
    if isinstance(value, Tensor):
        tensor = value.detach().cpu()
        if tensor.numel() <= 32:
            return tensor.tolist()
        return {
            "type": "tensor",
            "shape": list(tensor.shape),
            "dtype": str(tensor.dtype),
        }
    if isinstance(value, Mapping):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, tuple | list):
        return [json_safe(item) for item in value]
    return value


def compact_trainer_state(trainer_state: dict[str, Any]) -> dict[str, Any]:
    """Keep steering summaries compact while preserving checkpoint identity."""
    compact: dict[str, Any] = {}
    for key, value in trainer_state.items():
        if key == "metrics":
            if isinstance(value, Sequence) and not isinstance(value, str):
                compact["metrics_count"] = len(value)
                compact["final_metrics"] = json_safe(value[-1]) if value else None
            else:
                compact[key] = json_safe(value)
        elif key == "dead_tracker":
            compact[key] = json_safe(value)
        else:
            compact[key] = json_safe(value)
    return compact


@torch.no_grad()
def generate_images(
    adapter: VisualModelAdapter,
    prompts: Sequence[str],
    inference_config: dict[str, Any],
    *,
    seed: int,
    output_type: str = "pil",
) -> list[Any]:
    """Generate images with deterministic pipeline latents for one seed."""
    generator = torch.Generator(device=adapter.device.type)
    generator.manual_seed(seed)
    output = adapter.generate_images(
        prompts,
        inference_config,
        generator=generator,
        output_type=output_type,
    )
    if not isinstance(output.value, Sequence):
        raise TypeError("visual adapter image output must be a sequence")
    return list(output.value)


def run_decoder_direction_steering(
    config: dict[str, Any],
    *,
    checkpoint_path: str | Path,
    feature_id: int,
    alphas: Sequence[float],
    prompts: Sequence[str],
    output_dir: str | Path,
    model_checkpoint: str | None = None,
    layer: int | None = None,
    hook_name: str | None = None,
    seed: int | None = None,
    image_format: str = "png",
    save_baseline: bool = True,
    allow_normalized_direction: bool = False,
    alpha_scale: str = "raw",
) -> dict[str, Any]:
    """Run decoder-direction steering and save images plus a manifest."""
    start = time.perf_counter()
    run_dir = Path(output_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    persist_run_config(config, run_dir)
    checkpoint_path = resolve_checkpoint_path(checkpoint_path)
    direction, checkpoint_metadata, trainer_state = decoder_direction_for_feature(
        checkpoint_path,
        feature_id=feature_id,
        allow_normalized_direction=allow_normalized_direction,
    )
    raw_alphas, alpha_scale_value = scale_alphas(
        alphas,
        checkpoint_metadata,
        alpha_scale=alpha_scale,
    )
    hook_spec = resolve_hook_spec(config, layer=layer, hook_name=hook_name)

    runtime_config = config.get("runtime", {})
    model_config = dict(config.get("model", {}))
    model_config.setdefault("device", runtime_config.get("device", "cuda"))
    if model_checkpoint is not None:
        model_config["checkpoint"] = model_checkpoint
    resolved_seed = int(
        seed if seed is not None else config.get("inference", {}).get("seed", config.get("data", {}).get("seed", 0))
    )
    adapter = get_visual_adapter(str(model_config["type"]))
    adapter.load(model_config)
    transformer = adapter.visual_transformer()

    manifest_rows: list[dict[str, Any]] = []
    if save_baseline:
        baseline_images = generate_images(
            adapter,
            prompts,
            config.get("inference", {}),
            seed=resolved_seed,
        )
        manifest_rows.extend(
            save_images(
                baseline_images,
                output_dir=run_dir / "images",
                prefix="baseline",
                prompts=prompts,
                seed=resolved_seed,
                image_format=image_format,
            )
        )

    for requested_alpha, raw_alpha in zip(alphas, raw_alphas, strict=True):
        handle = register_transport_direction_hook(
            transformer,
            hook_spec,
            direction=direction,
            alpha=float(raw_alpha),
        )
        try:
            steered_images = generate_images(
                adapter,
                prompts,
                config.get("inference", {}),
                seed=resolved_seed,
            )
        finally:
            handle.remove()
        manifest_rows.extend(
            save_images(
                steered_images,
                output_dir=run_dir / "images",
                prefix=f"feature_{feature_id:05d}_alpha_{sanitize_alpha(float(raw_alpha))}",
                prompts=prompts,
                seed=resolved_seed,
                image_format=image_format,
                alpha=float(raw_alpha),
                requested_alpha=float(requested_alpha),
                alpha_scale=alpha_scale,
                alpha_scale_value=alpha_scale_value,
            )
        )

    write_jsonl(run_dir / "manifest.jsonl", manifest_rows)
    summary = {
        "feature_id": feature_id,
        "requested_alphas": [float(alpha) for alpha in alphas],
        "alpha_scale": alpha_scale,
        "alpha_scale_value": alpha_scale_value,
        "alphas": [float(alpha) for alpha in raw_alphas],
        "prompt_count": len(prompts),
        "seed": resolved_seed,
        "hook": {
            "name": hook_spec.name,
            "module_path": hook_spec.module_path,
            "activation_type": hook_spec.activation_type,
            "io": hook_spec.io,
            "index": hook_spec.index,
        },
        "sae_checkpoint": str(checkpoint_path),
        "checkpoint_metadata": checkpoint_metadata,
        "trainer_state": compact_trainer_state(trainer_state),
        "decoder_direction_norm": float(direction.norm().item()),
        "image_format": image_format,
        "baseline_saved": save_baseline,
        "manifest_path": "manifest.jsonl",
        "image_count": len(manifest_rows),
        "git_commit": git_commit(),
        "total_seconds": time.perf_counter() - start,
    }
    safe_summary = json_safe(summary)
    write_json(run_dir / "summary.json", safe_summary)
    return cast(dict[str, Any], safe_summary)


# ---------------------------------------------------------------------------
# Paper mode: relative-L2 strength rho * R(t) inside a region mask (Sec. 3.3).
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FeatureQuery:
    """Retrieve the steered feature for ``text`` (minus ``base`` for the contrastive query) from a feature index.

    ``index_path`` is the index ``manifest.json`` or the directory holding it.
    """

    text: str
    index_path: str | Path
    base: str | None = None


def _index_manifest(path: str | Path) -> Path:
    path = Path(path)
    return path / "manifest.json" if path.is_dir() else path


def _retrieve_feature(
    query: FeatureQuery,
    bundle: CheckpointBundle,
    *,
    checkpoint_sha256: str,
    feature_count: int,
    device: str,
    cache_dir: str | None,
    local_files_only: bool,
    retrieval_encoder: Mapping[str, Any] | None,
) -> tuple[int, dict[str, Any]]:
    """Top-1 feature of the direct or contrastive query, as the benchmark retrieves it."""
    text = query.text.strip()
    base = None if query.base is None else query.base.strip()
    if not text:
        raise ValueError("the retrieval query must not be empty")
    if base is not None and not base:
        raise ValueError("the contrastive base must not be empty")
    unit_id = bundle.metadata.get("unit_id")
    index = FeatureIndex.load(
        _index_manifest(query.index_path),
        expected_unit_id=unit_id if isinstance(unit_id, str) else None,
        expected_checkpoint_sha256=checkpoint_sha256,
    )
    if retrieval_encoder is not None and (
        str(retrieval_encoder["model"]) != index.encoder_model
        or str(retrieval_encoder["revision"]) != index.encoder_revision
    ):
        raise ValueError("feature index and protocol retrieval encoders do not match")
    if int(index.feature_ids.max()) >= feature_count:
        raise ValueError("feature index contains IDs outside the SAE dictionary")
    case = ConceptQuery(target_concept=text, source_conflict_concept=base)
    strategy: RetrievalStrategy = "direct" if base is None else "contrastive"
    encoder = SiglipTextEncoder(
        model_id=index.encoder_model,
        revision=index.encoder_revision,
        device=device,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
    )
    label = feature_query(case, strategy)
    embedding = feature_query_embeddings([case], strategy, encoder)[label]
    match = retrieve_embedding(index, label, embedding)
    del encoder
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return match.feature_id, {
        "query": match.query,
        "strategy": strategy,
        "target": text,
        "base": base,
        "score": match.score,
        "index_manifest": str(_index_manifest(query.index_path)),
        "index_sha256": match.index_sha256,
        "index_unit_id": index.unit_id,
        "encoder": {"model": index.encoder_model, "revision": index.encoder_revision, "device": device},
    }


def _region_token_mask(
    mask_path: str | Path | None, environment: ModelEnvironment
) -> tuple[Tensor, dict[str, Any] | None]:
    """The steered tokens: the region mask on the environment's token grid, or every token without a mask."""
    if mask_path is None:
        return torch.ones(environment.token_count, dtype=torch.bool), None
    mask = mask_image_to_token_mask(
        Image.open(mask_path),
        token_count=environment.token_count,
        token_grid=environment.token_grid,
    )
    selected = int(mask.sum())
    if selected < 2:
        raise ValueError(
            f"region mask {mask_path} selects {selected} of {environment.token_count} tokens; "
            "relative-L2 steering needs at least 2 (the benchmark leaves such rows unsteered)"
        )
    return mask, {
        "path": str(mask_path),
        "sha256": sha256_file(mask_path),
        "selected_tokens": selected,
        "token_count": environment.token_count,
        "token_grid": list(environment.token_grid),
    }


def _fixed_shape_batches(row_count: int, batch_size: int) -> list[tuple[list[int], int]]:
    """Row indices in batches of ``batch_size``, the last padded by repeating its last row, with the real counts."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    batches: list[tuple[list[int], int]] = []
    for start in range(0, row_count, batch_size):
        rows = list(range(start, min(start + batch_size, row_count)))
        real_count = len(rows)
        rows.extend([rows[-1]] * (batch_size - real_count))
        batches.append((rows, real_count))
    return batches


def _save_image(image: Any, path: Path, image_format: str) -> None:
    """Save and close one image; PNGs use the benchmark's lossless settings (``compress_level=6``)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    extension = image_format.lower()
    try:
        if extension == "png":
            image.save(path, format="PNG", compress_level=6)
        else:
            image.save(path, format="JPEG" if extension in {"jpg", "jpeg"} else extension.upper())
    finally:
        image.close()


def _close_images(images: Sequence[Any]) -> None:
    for image in images:
        close = getattr(image, "close", None)
        if callable(close):
            close()


def run_relative_l2_steering(
    environment: ModelEnvironment,
    *,
    layer: int,
    hook_mode: str,
    checkpoint_path: str | Path,
    residual_rms_by_step: Sequence[float],
    rhos: Sequence[float],
    prompts: Sequence[str],
    seed: int,
    output_dir: str | Path,
    feature_id: int | None = None,
    query: FeatureQuery | None = None,
    mask_path: str | Path | None = None,
    save_baseline: bool = True,
    image_format: str = "png",
    cache_dir: str | None = None,
    local_files_only: bool = False,
    retrieval_encoder: Mapping[str, Any] | None = None,
    adapter: VisualModelAdapter | None = None,
) -> dict[str, Any]:
    """Steer ``prompts`` with one SAE feature at relative-L2 strengths ``rho * R(t)``; the paper's intervention.

    ``environment`` is a model environment of a benchmark protocol and
    ``(layer, hook_mode)`` the steered block; ``residual_rms_by_step`` is its
    ``R(t)`` (from :func:`dscope.steering.calibration.load_residual_rms`).
    Give the feature as ``feature_id`` or as a ``query``. Every prompt is
    generated with ``seed``; rows are cut into batches of the environment's
    fixed batch size, padded like the benchmark's. Writes ``images/``,
    ``manifest.jsonl`` and ``summary.json`` and returns the summary.
    """
    start = time.perf_counter()
    if (feature_id is None) == (query is None):
        raise ValueError("give exactly one of feature_id and query")
    rho_values = [float(value) for value in rhos]
    if not rho_values or any(not math.isfinite(value) or value < 0 for value in rho_values):
        raise ValueError("rho values must be given, finite and non-negative")
    if not prompts:
        raise ValueError("provide at least one prompt")
    schedule = validate_relative_l2_schedule(residual_rms_by_step, environment)
    assert schedule is not None
    image_format = image_format.lower()
    run_dir = Path(output_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    checkpoint = resolve_checkpoint_path(checkpoint_path)
    checkpoint_sha256 = sha256_file(checkpoint)
    bundle = load_checkpoint(checkpoint, map_location="cpu")
    directions = bundle.sae.decoder_directions().float().cpu()
    retrieval: dict[str, Any] | None = None
    if query is not None:
        feature_id, retrieval = _retrieve_feature(
            query,
            bundle,
            checkpoint_sha256=checkpoint_sha256,
            feature_count=int(directions.shape[0]),
            device=str(environment.model_config["device"]),
            cache_dir=cache_dir,
            local_files_only=local_files_only,
            retrieval_encoder=retrieval_encoder,
        )
    assert feature_id is not None
    if not 0 <= int(feature_id) < directions.shape[0]:
        raise ValueError(f"feature must be in [0, {directions.shape[0]})")
    feature_id = int(feature_id)
    token_mask, mask_record = _region_token_mask(mask_path, environment)

    if adapter is None:
        adapter = get_visual_adapter(environment.adapter_name)
        adapter.load(environment.model_config)
    spec = adapter.resolve_visual_hook(int(layer), str(hook_mode))
    batches = _fixed_shape_batches(len(prompts), environment.fixed_batch_size)
    images_dir = run_dir / "images"
    manifest_rows: list[dict[str, Any]] = []

    if save_baseline:
        for rows, real_count in batches:
            output = adapter.generate_images(
                [prompts[row] for row in rows],
                environment.inference,
                generator=seeded_generators(adapter.device, [seed] * len(rows)),
                output_type="pil",
            )
            images = adapter_images(output, len(rows))
            _close_images(images[real_count:])
            for row, image in zip(rows[:real_count], images[:real_count], strict=True):
                path = images_dir / f"baseline_{row:06d}.{image_format}"
                _save_image(image, path, image_format)
                manifest_rows.append(
                    {"kind": "baseline", "prompt_index": row, "prompt": prompts[row], "seed": seed, "path": str(path)}
                )

    for rho in rho_values:
        for rows, real_count in batches:
            feature_ids = torch.tensor([feature_id] * len(rows), dtype=torch.int64)
            active = torch.ones(len(rows), dtype=torch.bool)
            images, scales = generate_relative_l2_decoder_batch(
                adapter,
                environment,
                spec,
                prompts=[prompts[row] for row in rows],
                seeds=[seed] * len(rows),
                directions=directions[feature_ids],
                normalizer=bundle.normalizer,
                token_masks=torch.stack([token_mask] * len(rows)),
                rho=torch.where(active, float(rho), 0.0),
                reference_l2=schedule,
            )
            _close_images(images[real_count:])
            for position, row in enumerate(rows[:real_count]):
                path = images_dir / f"feature_{feature_id:05d}_rho_{sanitize_alpha(rho)}_{row:06d}.{image_format}"
                _save_image(images[position], path, image_format)
                manifest_rows.append(
                    {
                        "kind": "steered",
                        "prompt_index": row,
                        "prompt": prompts[row],
                        "seed": seed,
                        "path": str(path),
                        "feature_id": feature_id,
                        "rho": rho,
                        **scales[position],
                    }
                )

    write_jsonl(run_dir / "manifest.jsonl", manifest_rows)
    summary = {
        "mode": "relative_l2",
        "environment": {
            "id": environment.environment_id,
            "adapter": environment.adapter_name,
            "checkpoint": environment.model_config.get("checkpoint"),
            "revision": environment.model_config.get("revision"),
            "inference": environment.inference,
            "fixed_batch_size": environment.fixed_batch_size,
            "token_grid": list(environment.token_grid),
            "uses_cfg": environment.uses_cfg,
        },
        "layer": int(layer),
        "hook_mode": str(hook_mode),
        "hook": {"name": spec.name, "module_path": spec.module_path, "io": spec.io, "index": spec.index},
        "sae_checkpoint": str(checkpoint),
        "checkpoint_sha256": checkpoint_sha256,
        "unit_id": bundle.metadata.get("unit_id"),
        "normalization": bundle.normalizer.config.type,
        "feature_id": feature_id,
        "retrieval": retrieval,
        "residual_rms_by_step": list(schedule),
        "rhos": rho_values,
        "mask": mask_record,
        "prompt_count": len(prompts),
        "seed": int(seed),
        "image_format": image_format,
        "baseline_saved": save_baseline,
        "manifest_path": "manifest.jsonl",
        "image_count": len(manifest_rows),
        "git_commit": git_commit(),
        "total_seconds": time.perf_counter() - start,
    }
    safe_summary = json_safe(summary)
    write_json(run_dir / "summary.json", safe_summary)
    return cast(dict[str, Any], safe_summary)
