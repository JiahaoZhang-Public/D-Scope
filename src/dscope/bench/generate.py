"""Benchmark generation (paper Sec. 4.3, App. D): references, anchors, SAE-feature steering and Oracle Dense.

Every generation of a ``(case, seed)`` row starts from the noise of
``manual_seed(seed)`` and uses the same fixed-shape batches
(``dscope.bench.cases``), so a steered image differs from its source reference
only by the intervention.

- **References** (:func:`generate_references`): ``source.png`` from the source
  prompt and ``target.png`` from the target prompt, with identical noise.
- **Anchors**: ``no_intervention`` regenerates the source prompt
  (:func:`generate_no_intervention`) or reuses the source reference
  (:func:`register_no_intervention_reference`); ``prompt_rewrite`` is the machine
  key of the **Oracle Prompt** baseline, the supplied target prompt with the
  same noise, which reuses the target references (:func:`register_prompt_rewrite`).
- **SAE features** (:func:`generate_sae_conditions`, :func:`generate_sae_worker`):
  retrieve the top-1 feature of each case with the direct or contrastive query
  (``dscope.retrieval``) and add its decoder direction to the source-mask tokens
  at every denoising step, scaled to the relative-L2 strength ``rho * R(t)``.
- **Oracle Dense** (:func:`generate_dense_conditions`): the same intervention
  with the privileged direction ``mean(target activations in the target mask) -
  mean(source activations in the source mask)``, recomputed at every step.

Strength is always relative-L2 (``dscope.steering.strength``): the per-step
residual RMS ``R(t)`` comes from a calibration record
(``dscope.bench.calibrate``, ``dscope.steering.calibration.load_residual_rms``).
Condition names are ``sae__<unit>[__<strategy>]__rho<token>`` and
``steering_vector__rho<token>`` with :func:`condition_token`; the strategy part
is present when the protocol registers more than one retrieval strategy.

``batch_callback``, ``condition_callback`` and ``skip_condition`` let a caller
score the generated images in memory (``dscope.bench.evaluate.InMemoryScorer``);
``write_images=False`` then skips the PNG files.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import torch
from PIL import Image
from torch import Tensor
from torch.utils.hooks import RemovableHandle

from dscope.bench.cases import CaseSeed, case_seed_rows, fixed_batches
from dscope.bench.environments import load_adapter
from dscope.bench.io import (
    ParallelImageWriter,
    adapter_images,
    append_jsonl,
    close_image,
    condition_metadata_path,
    existing_batch_outputs,
    write_manifest,
)
from dscope.bench.runs import MASK_SOURCE, MASK_TARGET, SOURCE_IMG, STEERED_IMG, TARGET_IMG, cond_dir, ref_dir
from dscope.bench.schema import BenchmarkCase
from dscope.hooks import HookSpec
from dscope.hooks.resolver import resolve_module_path
from dscope.hub.digest import sha256_file
from dscope.index.index import FeatureIndex
from dscope.models import VisualModelAdapter
from dscope.models.environment import ModelEnvironment
from dscope.retrieval.match import retrieve_embedding
from dscope.retrieval.query import RetrievalStrategy, feature_query, feature_query_embeddings
from dscope.retrieval.text import SiglipTextEncoder
from dscope.sae.checkpoint import CheckpointBundle, load_checkpoint
from dscope.steering.calibration import (
    conditional_rows,
    seeded_generators,
    validate_relative_l2_schedule,
)
from dscope.steering.generation import (
    ScaleReports,
    expand_cfg,
    generate_relative_l2_decoder_batch,
    run_hooked_generation,
)
from dscope.steering.masks import mask_image_to_token_mask
from dscope.steering.strength import register_relative_l2_raw_direction_hook

__all__ = [
    "BatchCallback",
    "capture_block_activation_steps",
    "condition_token",
    "dense_condition_name",
    "direction_digest",
    "expand_cfg",
    "generate_dense_conditions",
    "generate_no_intervention",
    "generate_references",
    "generate_sae_conditions",
    "generate_sae_worker",
    "load_token_masks",
    "masked_means",
    "register_no_intervention_reference",
    "register_prompt_rewrite",
    "sae_condition_name",
]

# (condition, metadata rows, images) of the real rows of one generated batch.
BatchCallback = Callable[[str, Sequence[Mapping[str, Any]], Sequence[Any]], None]

# Hidden width of the layer-14 residual stream of both generators.
_HIDDEN_WIDTH = 1152


def condition_token(value: float) -> str:
    """Strength token of a condition name: ``0.05 -> 0p05``, ``1.0 -> 1``, ``-0.5 -> neg0p5``."""
    return f"{value:g}".replace("-", "neg").replace(".", "p")


def sae_condition_name(unit_id: str, strength: float, *, strategy_token: str) -> str:
    """``sae__<unit><strategy_token>__rho<token>``; ``strategy_token`` is ``""`` or ``"__<strategy>"``."""
    return f"sae__{unit_id}{strategy_token}__rho{condition_token(float(strength))}"


def dense_condition_name(strength: float) -> str:
    """Oracle Dense condition name ``steering_vector__rho<token>``."""
    return f"steering_vector__rho{condition_token(float(strength))}"


def _relative_schedule(values: Sequence[float], environment: ModelEnvironment) -> tuple[float, ...]:
    schedule = validate_relative_l2_schedule(values, environment)
    if schedule is None:
        raise ValueError("relative-L2 steering requires the per-step residual RMS R(t) (residual_rms_by_step)")
    return schedule


def generate_references(
    protocol: Mapping[str, Any],
    environment: ModelEnvironment,
    cases: Sequence[BenchmarkCase],
    *,
    output_root: str | Path,
    seeds: Sequence[int],
    png_compress_level: int = 6,
    png_writer_threads: int = 1,
) -> dict[str, int]:
    """Generate source/target images with identical per-row latent seeds."""
    del protocol
    adapter = load_adapter(environment)
    root = Path(output_root)
    generated = skipped = 0
    with ParallelImageWriter(workers=png_writer_threads, compress_level=png_compress_level) as writer:
        for batch in fixed_batches(case_seed_rows(cases, seeds), environment.fixed_batch_size):
            source_output = adapter.generate_images(
                [row.case.source_prompt for row in batch],
                environment.inference,
                generator=seeded_generators(adapter.device, [row.seed for row in batch]),
                output_type="pil",
            )
            target_output = adapter.generate_images(
                [row.case.target_prompt for row in batch],
                environment.inference,
                generator=seeded_generators(adapter.device, [row.seed for row in batch]),
                output_type="pil",
            )
            source_images = adapter_images(source_output, len(batch))
            target_images = adapter_images(target_output, len(batch))
            for index, row in enumerate(batch):
                if row.padding:
                    close_image(source_images[index])
                    close_image(target_images[index])
                    continue
                directory = ref_dir(root, row.case.case_id, row.seed)
                source_path = directory / SOURCE_IMG
                target_path = directory / TARGET_IMG
                if source_path.exists() and target_path.exists():
                    skipped += 2
                    close_image(source_images[index])
                    close_image(target_images[index])
                    continue
                writer.submit(source_images[index], source_path)
                writer.submit(target_images[index], target_path)
                generated += 2
    write_manifest(root, environment, ["prompt_rewrite"])
    return {"generated": generated, "skipped": skipped}


def load_token_masks(
    root: Path,
    batch: Sequence[CaseSeed],
    environment: ModelEnvironment,
    *,
    target: bool,
) -> tuple[Tensor, Tensor]:
    """Token masks of the source (or target) reference masks of ``batch`` and whether each has >= 2 tokens.

    A missing mask file gives an all-false mask and an inactive row.
    """
    masks: list[Tensor] = []
    active: list[bool] = []
    name = MASK_TARGET if target else MASK_SOURCE
    for row in batch:
        path = ref_dir(root, row.case.case_id, row.seed) / name
        if not path.exists():
            masks.append(torch.zeros(environment.token_count, dtype=torch.bool))
            active.append(False)
            continue
        mask = mask_image_to_token_mask(
            Image.open(path),
            token_count=environment.token_count,
            token_grid=environment.token_grid,
        )
        masks.append(mask)
        active.append(bool(mask.sum() >= 2))
    return torch.stack(masks), torch.tensor(active, dtype=torch.bool)


def generate_no_intervention(
    environment: ModelEnvironment,
    cases: Sequence[BenchmarkCase],
    *,
    output_root: str | Path,
    references_root: str | Path,
    seeds: Sequence[int],
    png_compress_level: int = 6,
    png_writer_threads: int = 1,
) -> dict[str, int]:
    """True same-seed source-prompt regeneration for the noise-floor anchor."""
    adapter = load_adapter(environment)
    root = Path(output_root)
    condition = "no_intervention"
    generated = skipped = 0
    with ParallelImageWriter(workers=png_writer_threads, compress_level=png_compress_level) as writer:
        for batch in fixed_batches(case_seed_rows(cases, seeds), environment.fixed_batch_size):
            output = adapter.generate_images(
                [row.case.source_prompt for row in batch],
                environment.inference,
                generator=seeded_generators(adapter.device, [row.seed for row in batch]),
                output_type="pil",
            )
            images = adapter_images(output, len(batch))
            for index, row in enumerate(batch):
                if row.padding:
                    close_image(images[index])
                    continue
                path = cond_dir(root, condition, row.case.case_id, row.seed) / STEERED_IMG
                if path.exists():
                    skipped += 1
                    close_image(images[index])
                    continue
                writer.submit(images[index], path)
                generated += 1
    write_manifest(root, environment, [condition], references_root=references_root)
    return {"generated": generated, "skipped": skipped}


def register_no_intervention_reference(
    environment: ModelEnvironment,
    *,
    output_root: str | Path,
    references_root: str | Path,
) -> dict[str, int]:
    """Use the source reference directly when generation is deterministic."""
    root = Path(output_root)
    write_manifest(root, environment, ["no_intervention"], references_root=references_root)
    path = root / "manifest.json"
    body = json.loads(path.read_text(encoding="utf-8"))
    body["conditions"]["no_intervention"]["reuse_source_reference"] = True
    path.write_text(json.dumps(body, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {"generated": 0, "skipped": 0}


def register_prompt_rewrite(
    environment: ModelEnvironment,
    *,
    output_root: str | Path,
    references_root: str | Path,
) -> dict[str, int]:
    """Register the shared target references as the Oracle Prompt (``prompt_rewrite``) anchor."""
    write_manifest(
        Path(output_root),
        environment,
        ["prompt_rewrite"],
        references_root=references_root,
    )
    return {"generated": 0, "skipped": 0}


def _resolve_feature_encoder(
    protocol: Mapping[str, Any],
    index: FeatureIndex,
    *,
    device: str,
    cache_dir: str | None,
    local_files_only: bool,
) -> SiglipTextEncoder:
    retrieval = cast(Mapping[str, Any], protocol["retrieval"])
    encoder = cast(Mapping[str, Any], retrieval["encoder"])
    _validate_feature_encoder(index, encoder)
    return SiglipTextEncoder(
        model_id=index.encoder_model,
        revision=index.encoder_revision,
        device=device,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
    )


def _validate_feature_encoder(index: FeatureIndex, encoder: Mapping[str, Any]) -> None:
    if str(encoder["model"]) != index.encoder_model or str(encoder["revision"]) != index.encoder_revision:
        raise ValueError("feature index and protocol retrieval encoders do not match")


def generate_sae_conditions(
    protocol: Mapping[str, Any],
    environment: ModelEnvironment,
    cases: Sequence[BenchmarkCase],
    *,
    output_root: str | Path,
    references_root: str | Path,
    seeds: Sequence[int],
    unit_id: str,
    checkpoint_path: str | Path,
    checkpoint_sha256: str,
    feature_index_path: str | Path,
    feature_index_sha256: str,
    strengths: Sequence[float],
    cache_dir: str | None,
    local_files_only: bool,
    residual_rms_by_step: Sequence[float],
    png_compress_level: int = 6,
    png_writer_threads: int = 1,
    adapter: VisualModelAdapter | None = None,
    retrieval_strategy: RetrievalStrategy = "direct",
    query_embeddings: Mapping[str, Tensor] | None = None,
    batch_callback: BatchCallback | None = None,
    condition_callback: Callable[[str], None] | None = None,
    skip_condition: Callable[[str], bool] | None = None,
    write_images: bool = True,
) -> dict[str, int]:
    """Retrieve top-1 features and generate every requested SAE strength ``rho``."""
    if not write_images and batch_callback is None:
        raise ValueError("write_images=False requires a batch callback")
    retrieval = cast(Mapping[str, Any], protocol["retrieval"])
    registered_strategies = tuple(str(value) for value in retrieval.get("strategies", ["direct"]))
    if retrieval_strategy not in registered_strategies:
        raise ValueError(f"retrieval strategy is not registered: {retrieval_strategy}")
    strategy_token = f"__{retrieval_strategy}" if len(registered_strategies) > 1 else ""
    relative_schedule = _relative_schedule(residual_rms_by_step, environment)
    if sha256_file(checkpoint_path) != checkpoint_sha256:
        raise ValueError("SAE checkpoint SHA256 mismatch")
    bundle: CheckpointBundle = load_checkpoint(checkpoint_path, map_location="cpu")
    index = FeatureIndex.load(
        feature_index_path,
        expected_unit_id=unit_id,
        expected_checkpoint_sha256=checkpoint_sha256,
        expected_manifest_sha256=feature_index_sha256,
    )
    queries = sorted({feature_query(case, retrieval_strategy) for case in cases})
    if query_embeddings is None:
        encoder = _resolve_feature_encoder(
            protocol,
            index,
            device=environment.model_config["device"],
            cache_dir=cache_dir,
            local_files_only=local_files_only,
        )
        query_embeddings = feature_query_embeddings(cases, retrieval_strategy, encoder)
        matches = {query: retrieve_embedding(index, query, query_embeddings[query]) for query in queries}
        del encoder
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    else:
        encoder_config = cast(Mapping[str, Any], retrieval["encoder"])
        _validate_feature_encoder(index, encoder_config)
        missing = set(queries) - set(query_embeddings)
        if missing:
            raise ValueError(f"missing cached query embeddings: {sorted(missing)}")
        matches = {query: retrieve_embedding(index, query, query_embeddings[query]) for query in queries}
    if adapter is None:
        adapter = load_adapter(environment)
    layer = int(cast(Mapping[str, Any], protocol["experiment"])["layer"])
    hook_mode = str(cast(Mapping[str, Any], protocol["experiment"])["hook_mode"])
    spec = adapter.resolve_visual_hook(layer, hook_mode)
    directions = bundle.sae.decoder_directions().float().cpu()
    if directions.shape[1] != _HIDDEN_WIDTH:
        raise ValueError(f"layer-14 SAE directions must have hidden width {_HIDDEN_WIDTH}")
    if int(index.feature_ids.max()) >= directions.shape[0]:
        raise ValueError("feature index contains IDs outside the SAE dictionary")
    root = Path(output_root)
    write_manifest(root, environment, [], references_root=references_root)
    generated = skipped = 0
    condition_names: list[str] = []
    loaded_adapter = adapter
    with ParallelImageWriter(workers=png_writer_threads, compress_level=png_compress_level) as writer:
        for strength in strengths:
            condition = sae_condition_name(unit_id, float(strength), strategy_token=strategy_token)
            condition_names.append(condition)
            if skip_condition is not None and skip_condition(condition):
                continue
            metadata_rows: list[dict[str, Any]] = []
            for batch in fixed_batches(case_seed_rows(cases, seeds), environment.fixed_batch_size):
                if write_images:
                    existing, real_rows = existing_batch_outputs(root, condition, batch)
                    if existing == real_rows:
                        skipped += existing
                        continue
                token_masks, active = load_token_masks(root, batch, environment, target=False)
                feature_ids = torch.tensor(
                    [matches[feature_query(row.case, retrieval_strategy)].feature_id for row in batch],
                    dtype=torch.int64,
                )
                row_directions = directions[feature_ids]
                row_scale = torch.where(active, float(strength), 0.0)
                images, scales = generate_relative_l2_decoder_batch(
                    loaded_adapter,
                    environment,
                    spec,
                    prompts=[row.case.source_prompt for row in batch],
                    seeds=[row.seed for row in batch],
                    directions=row_directions,
                    normalizer=bundle.normalizer,
                    token_masks=token_masks,
                    rho=row_scale,
                    reference_l2=relative_schedule,
                )
                callback_images: list[Any] = []
                callback_rows: list[dict[str, Any]] = []
                image_paths: list[Path] = []
                for index_in_batch, row in enumerate(batch):
                    if row.padding:
                        close_image(images[index_in_batch])
                        continue
                    path = cond_dir(root, condition, row.case.case_id, row.seed) / STEERED_IMG
                    if write_images and path.exists():
                        skipped += 1
                        close_image(images[index_in_batch])
                        continue
                    match = matches[feature_query(row.case, retrieval_strategy)]
                    retrieval_base = (
                        None
                        if retrieval_strategy == "direct"
                        else row.case.source_conflict_concept or row.case.region_concept
                    )
                    metadata = {
                        "case_id": row.case.case_id,
                        "seed": row.seed,
                        "feature_id": match.feature_id,
                        "retrieval_query": match.query,
                        "retrieval_strategy": retrieval_strategy,
                        "retrieval_target": row.case.target_concept,
                        "retrieval_base": retrieval_base,
                        "retrieval_score": match.score,
                        "retrieval_evidence_count": index.evidence_count,
                        "retrieval_embedding_variant": index.embedding_variant,
                        "feature_index_sha256": match.index_sha256,
                        "active_mask": bool(active[index_in_batch]),
                        **scales[index_in_batch],
                    }
                    metadata["rho"] = float(strength)
                    metadata_rows.append(metadata)
                    callback_rows.append(metadata)
                    callback_images.append(images[index_in_batch])
                    image_paths.append(path)
                    generated += 1
                if batch_callback is not None and callback_rows:
                    try:
                        batch_callback(condition, callback_rows, callback_images)
                    except Exception:
                        for image in callback_images:
                            close_image(image)
                        raise
                if write_images:
                    for image, path in zip(callback_images, image_paths, strict=True):
                        writer.submit(image, path)
                else:
                    for image in callback_images:
                        close_image(image)
            writer.flush()
            append_jsonl(condition_metadata_path(root, condition), metadata_rows)
            if condition_callback is not None:
                condition_callback(condition)
    write_manifest(root, environment, condition_names, references_root=references_root)
    return {"generated": generated, "skipped": skipped}


def generate_sae_worker(
    protocol: Mapping[str, Any],
    environment: ModelEnvironment,
    cases: Sequence[BenchmarkCase],
    *,
    output_root: str | Path,
    references_root: str | Path,
    seeds: Sequence[int],
    assets: Sequence[Mapping[str, Any]],
    strengths: Sequence[float],
    cache_dir: str | None,
    local_files_only: bool,
    residual_rms_by_step: Sequence[float],
    strengths_by_unit: Mapping[str, Sequence[float]] | None = None,
    png_compress_level: int = 6,
    png_writer_threads: int = 1,
    batch_callback: BatchCallback | None = None,
    condition_callback: Callable[[str], None] | None = None,
    skip_condition: Callable[[str], bool] | None = None,
    write_images: bool = True,
    retrieval_strategy: RetrievalStrategy = "direct",
) -> dict[str, int]:
    """Generate several SAE units' conditions while loading the text encoder and the generator once.

    ``assets`` lists ``unit_id``, ``checkpoint_path``, ``checkpoint_sha256``,
    ``feature_index_path`` and ``feature_index_sha256`` per unit; the query
    embeddings are encoded once with the protocol's retrieval encoder.
    """
    if not assets:
        raise ValueError("SAE worker requires at least one unit")
    retrieval = cast(Mapping[str, Any], protocol["retrieval"])
    encoder_config = cast(Mapping[str, Any], retrieval["encoder"])
    encoder = SiglipTextEncoder(
        model_id=str(encoder_config["model"]),
        revision=str(encoder_config["revision"]),
        device=environment.model_config["device"],
        cache_dir=cache_dir,
        local_files_only=local_files_only,
    )
    query_embeddings = feature_query_embeddings(cases, retrieval_strategy, encoder)
    del encoder
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    adapter = load_adapter(environment)
    totals = {"generated": 0, "skipped": 0}
    for asset in assets:
        unit_id = str(asset["unit_id"])
        unit_strengths = strengths if strengths_by_unit is None else strengths_by_unit[unit_id]
        result = generate_sae_conditions(
            protocol,
            environment,
            cases,
            output_root=output_root,
            references_root=references_root,
            seeds=seeds,
            unit_id=unit_id,
            checkpoint_path=cast(str | Path, asset["checkpoint_path"]),
            checkpoint_sha256=str(asset["checkpoint_sha256"]),
            feature_index_path=cast(str | Path, asset["feature_index_path"]),
            feature_index_sha256=str(asset["feature_index_sha256"]),
            strengths=unit_strengths,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
            residual_rms_by_step=residual_rms_by_step,
            png_compress_level=png_compress_level,
            png_writer_threads=png_writer_threads,
            adapter=adapter,
            retrieval_strategy=retrieval_strategy,
            query_embeddings=query_embeddings,
            batch_callback=batch_callback,
            condition_callback=condition_callback,
            skip_condition=skip_condition,
            write_images=write_images,
        )
        totals["generated"] += result["generated"]
        totals["skipped"] += result["skipped"]
    return totals


def _tensor_output(output: object, spec: HookSpec) -> Tensor:
    if isinstance(output, Tensor):
        if spec.index is not None:
            raise ValueError("hook index cannot select from a tensor output")
        return output
    if isinstance(output, tuple | list):
        selected = spec.index
        if selected is None:
            selected = next((position for position, item in enumerate(output) if isinstance(item, Tensor)), None)
        if selected is not None and isinstance(output[selected], Tensor):
            return cast(Tensor, output[selected])
    raise TypeError(f"unsupported hook output type: {type(output).__name__}")


def capture_block_activation_steps(
    adapter: VisualModelAdapter,
    environment: ModelEnvironment,
    spec: HookSpec,
    batch: Sequence[CaseSeed],
    *,
    target: bool,
) -> list[Tensor]:
    """Capture the conditional rows of the hooked block output at every inference step (float32, CPU)."""
    if spec.io != "output":
        raise ValueError("residual-stream capture requires an output hook")
    prompts = [row.case.target_prompt if target else row.case.source_prompt for row in batch]
    values: list[Tensor] = []
    module = resolve_module_path(adapter.visual_transformer(), spec.module_path)

    def hook(_module: torch.nn.Module, _inputs: tuple[object, ...], output: object) -> None:
        value = conditional_rows(_tensor_output(output, spec), len(batch), environment.uses_cfg)
        values.append(value.detach().float().cpu())

    handle = module.register_forward_hook(hook)
    try:
        result = adapter.generate_images(
            prompts,
            environment.inference,
            generator=seeded_generators(adapter.device, [row.seed for row in batch]),
            output_type="latent",
        )
        del result
    finally:
        handle.remove()
    expected = int(environment.inference["num_inference_steps"])
    if len(values) != expected:
        raise RuntimeError(f"activation hook ran {len(values)} times, expected {expected}")
    return values


def masked_means(value: Tensor, masks: Tensor) -> tuple[Tensor, Tensor]:
    """Per-row mean of the token vectors inside each mask; rows with fewer than 2 tokens stay zero and inactive."""
    means = torch.zeros(value.shape[0], value.shape[-1], dtype=torch.float32)
    active = torch.zeros(value.shape[0], dtype=torch.bool)
    for row in range(value.shape[0]):
        mask = masks[row]
        if int(mask.sum()) >= 2:
            means[row] = value[row, mask].mean(dim=0)
            active[row] = True
    return means, active


def direction_digest(direction: Tensor) -> str:
    """SHA-256 of a direction's float32 bytes."""
    return hashlib.sha256(direction.detach().float().cpu().contiguous().numpy().tobytes()).hexdigest()


def generate_dense_conditions(
    protocol: Mapping[str, Any],
    environment: ModelEnvironment,
    cases: Sequence[BenchmarkCase],
    *,
    output_root: str | Path,
    references_root: str | Path,
    seeds: Sequence[int],
    strengths: Sequence[float],
    residual_rms_by_step: Sequence[float],
    png_compress_level: int = 6,
    png_writer_threads: int = 1,
    batch_callback: BatchCallback | None = None,
    condition_callback: Callable[[str], None] | None = None,
    skip_condition: Callable[[str], bool] | None = None,
    write_images: bool = True,
) -> dict[str, int]:
    """Generate the privileged Oracle Dense (target-minus-source residual-stream) baselines."""
    if not write_images and batch_callback is None:
        raise ValueError("write_images=False requires a batch callback")
    relative_schedule = _relative_schedule(residual_rms_by_step, environment)
    adapter = load_adapter(environment)
    experiment = cast(Mapping[str, Any], protocol["experiment"])
    spec = adapter.resolve_visual_hook(int(experiment["layer"]), str(experiment["hook_mode"]))
    root = Path(output_root)
    write_manifest(root, environment, [], references_root=references_root)
    generated = skipped = 0
    conditions = [(float(strength), dense_condition_name(float(strength))) for strength in strengths]
    pending = [
        (strength, condition)
        for strength, condition in conditions
        if skip_condition is None or not skip_condition(condition)
    ]
    with ParallelImageWriter(workers=png_writer_threads, compress_level=png_compress_level) as writer:
        for batch in fixed_batches(case_seed_rows(cases, seeds), environment.fixed_batch_size):
            source_masks, source_active = load_token_masks(root, batch, environment, target=False)
            target_masks, target_active = load_token_masks(root, batch, environment, target=True)
            source_steps = capture_block_activation_steps(adapter, environment, spec, batch, target=False)
            target_steps = capture_block_activation_steps(adapter, environment, spec, batch, target=True)
            directions_by_step: list[Tensor] = []
            active = source_active & target_active
            for source, target in zip(source_steps, target_steps, strict=True):
                source_means, source_mean_active = masked_means(source, source_masks)
                target_means, target_mean_active = masked_means(target, target_masks)
                directions = target_means - source_means
                directions_by_step.append(directions)
                active &= source_mean_active & target_mean_active
                active &= directions.square().sum(dim=1) > 0
            for strength, condition in pending:
                row_scale = torch.where(active, float(strength), 0.0)
                expanded_directions = [expand_cfg(direction, environment) for direction in directions_by_step]

                def hook_factory(
                    reports: ScaleReports,
                    directions: list[Tensor] = expanded_directions,
                    masks: Tensor = source_masks,
                    scale_values: Tensor = row_scale,
                ) -> tuple[HookSpec, RemovableHandle]:
                    handle = register_relative_l2_raw_direction_hook(
                        adapter.visual_transformer(),
                        spec,
                        direction=directions,
                        token_masks=expand_cfg(masks, environment),
                        rho=expand_cfg(scale_values, environment),
                        reference_l2=relative_schedule,
                        scale_label="dense_raw",
                        reports=reports,
                    )
                    return spec, handle

                images, scales = run_hooked_generation(
                    adapter,
                    environment,
                    prompts=[row.case.source_prompt for row in batch],
                    seeds=[row.seed for row in batch],
                    hook_factory=hook_factory,
                )
                metadata_rows: list[dict[str, Any]] = []
                callback_rows: list[dict[str, Any]] = []
                callback_images: list[Any] = []
                image_paths: list[Path] = []
                for index_in_batch, row in enumerate(batch):
                    if row.padding:
                        close_image(images[index_in_batch])
                        continue
                    path = cond_dir(root, condition, row.case.case_id, row.seed) / STEERED_IMG
                    if write_images and path.exists():
                        skipped += 1
                        close_image(images[index_in_batch])
                        continue
                    metadata = {
                        "case_id": row.case.case_id,
                        "seed": row.seed,
                        "active_mask": bool(active[index_in_batch]),
                        **scales[index_in_batch],
                    }
                    metadata["rho"] = float(strength)
                    metadata["direction_sha256_by_step"] = [
                        direction_digest(direction[index_in_batch]) for direction in directions_by_step
                    ]
                    metadata_rows.append(metadata)
                    callback_rows.append(metadata)
                    callback_images.append(images[index_in_batch])
                    image_paths.append(path)
                    generated += 1
                if batch_callback is not None and callback_rows:
                    try:
                        batch_callback(condition, callback_rows, callback_images)
                    except Exception:
                        for image in callback_images:
                            close_image(image)
                        raise
                if write_images:
                    for image, path in zip(callback_images, image_paths, strict=True):
                        writer.submit(image, path)
                else:
                    for image in callback_images:
                        close_image(image)
                append_jsonl(condition_metadata_path(root, condition), metadata_rows)
        writer.flush()
    if condition_callback is not None:
        for _, condition in pending:
            condition_callback(condition)
    write_manifest(root, environment, [condition for _, condition in conditions], references_root=references_root)
    return {"generated": generated, "skipped": skipped}
