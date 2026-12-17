"""``dscope evaluate dictionary``: evaluate a complete multi-SAE training run on one shared evaluation stream.

Generates the held-out evaluation images once with the run's diffusion model,
feeds the captured activations of every hook to every trained unit
(``dscope.evaluate.report``), then scores the sampled features' top unique-image
crops with the frozen visual encoders (``dscope.evaluate.coherence``). Writes
``images/``, ``images.jsonl``, ``semantic_evidence.jsonl``,
``semantic_feature_scores.jsonl``, ``unit_metrics.jsonl``, ``config.yaml`` and
``summary.json``.
"""

from __future__ import annotations

import gc
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import yaml
from PIL import Image

from dscope.config import load_config
from dscope.data import load_laion_coco_prompts, partition_prompts
from dscope.evaluate.coherence import VisualEncoderConfig, build_visual_encoder, evaluate_semantic_coherence
from dscope.evaluate.report import (
    ReconstructionMoments,
    TopEvidenceTracker,
    UnitRuntime,
    deterministic_feature_sample,
    evaluate_unit_batch,
    move_normalizer,
    semantic_unit_summaries,
    unit_metrics,
)
from dscope.hub.digest import ids_sha256, sha256_file
from dscope.models import VisualModelAdapter, get_visual_adapter
from dscope.runtime import git_commit
from dscope.sae.checkpoint import load_checkpoint
from dscope.train.config import MultiSAEPlan, resolve_multi_sae_plan
from dscope.train.io import write_json, write_jsonl
from dscope.train.logging import init_wandb, require_wandb
from dscope.train.streams.double_buffer import flatten_activation

__all__ = ["load_units", "run_post_training_evaluation"]


def load_units(
    run_dir: Path,
    plan: MultiSAEPlan,
    *,
    adapter: VisualModelAdapter,
    device: torch.device,
    sample_count: int,
    sample_seed: int,
    top_units: int,
) -> tuple[list[UnitRuntime], dict[str, str]]:
    """Load every unit's ``best.pt`` checkpoint and its streaming evaluation state."""
    hook_names: dict[str, str] = {}
    for request in plan.activation_requests:
        hook_names[request.key] = adapter.resolve_visual_hook(request.layer, request.hook).name

    runtimes: list[UnitRuntime] = []
    expected_feature_count: int | None = None
    for ordinal, spec in enumerate(plan.units):
        checkpoint = run_dir / "units" / spec.id / "checkpoints" / "best.pt"
        if not checkpoint.is_file():
            raise FileNotFoundError(f"best checkpoint does not exist: {checkpoint}")
        digest = sha256_file(checkpoint)
        bundle = load_checkpoint(checkpoint, map_location="cpu")
        if bundle.metadata.get("unit_id") != spec.id:
            raise RuntimeError(f"checkpoint unit mismatch for {spec.id}")
        if bundle.metadata.get("checkpoint_role") != "best":
            raise RuntimeError(f"checkpoint is not marked best: {checkpoint}")
        # ``train(False)`` puts the module in inference mode (identical to the ``eval`` method).
        bundle.sae.to(device).train(False)
        move_normalizer(bundle, device)
        feature_count = bundle.sae.config.n_features
        if expected_feature_count is None:
            expected_feature_count = feature_count
        elif feature_count != expected_feature_count:
            raise ValueError("all units in one shared evaluation must have the same dictionary size")
        sampled = deterministic_feature_sample(
            spec.id,
            feature_count=feature_count,
            sample_count=sample_count,
            seed=sample_seed,
        )
        raw_moments = None if bundle.normalizer.config.type == "layernorm_sqrt_d" else ReconstructionMoments()
        runtimes.append(
            UnitRuntime(
                ordinal=ordinal,
                spec=spec,
                bundle=bundle,
                checkpoint_path=checkpoint,
                checkpoint_sha256=digest,
                hook_name=hook_names[spec.activation.key],
                sampled_features=sampled,
                positive_counts=torch.zeros(feature_count, dtype=torch.long, device=device),
                raw_moments=raw_moments,
                evidence=TopEvidenceTracker(feature_indices=sampled, top_units=top_units),
            )
        )
    return runtimes, hook_names


def run_post_training_evaluation(
    evaluation_config_path: str | Path,
    *,
    training_run: str | Path,
    output_dir: str | Path,
    prompt_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run shared reconstruction, utilization, and semantic evaluation."""
    evaluation_config_path = Path(evaluation_config_path)
    training_run = Path(training_run)
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"refusing to reuse evaluation output directory: {output_dir}")
    process_started = time.perf_counter()
    evaluation_config = load_config(evaluation_config_path)
    # A W&B block that cannot run fails here, before any output or model exists.
    require_wandb(evaluation_config)
    output_dir.mkdir(parents=True)
    images_dir = output_dir / "images"
    images_dir.mkdir()

    protocol = dict(evaluation_config["post_training_evaluation"])
    semantic = dict(evaluation_config["semantic_coherence"])
    training_config = load_config(training_run / "config.yaml")
    if prompt_path is not None:
        training_config.setdefault("data", {})["prompt_path"] = str(prompt_path)
    plan = resolve_multi_sae_plan(training_config)
    device = torch.device(str(protocol.get("device", "cuda")))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("post-training evaluation requires CUDA")

    image_count = int(protocol.get("image_count", 1000))
    prompt_batch_size = int(protocol.get("prompt_batch_size", 8))
    if image_count <= 0 or prompt_batch_size <= 0 or image_count % prompt_batch_size:
        raise ValueError("image_count must be positive and divisible by prompt_batch_size")
    sample_count = int(protocol.get("semantic_feature_sample_count", 184))
    sample_seed = int(protocol.get("semantic_feature_sample_seed", 0))
    seed_offset = int(protocol.get("generation_seed_offset", 20_000))
    top_units = int(semantic.get("top_units", 64))
    compute_dtype = str(protocol.get("sae_compute_dtype", "bf16"))
    sae_batch_size_tokens = int(protocol.get("sae_batch_size_tokens", 4096))
    storage_dtype_name = str(protocol.get("activation_storage_dtype", "bf16"))
    storage_dtypes = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
    if storage_dtype_name not in storage_dtypes:
        raise ValueError(f"unsupported activation_storage_dtype: {storage_dtype_name}")
    storage_dtype = storage_dtypes[storage_dtype_name]

    source_prompt_path = Path(training_config["data"]["prompt_path"])
    expected_prompt_sha = str(training_config["data"].get("prompt_sha256", ""))
    actual_prompt_sha = sha256_file(source_prompt_path)
    if expected_prompt_sha and expected_prompt_sha != "required" and expected_prompt_sha != actual_prompt_sha:
        raise RuntimeError("prompt dataset SHA256 does not match the training config")
    dataset = load_laion_coco_prompts(source_prompt_path)
    _, _, evaluation_split = partition_prompts(
        dataset,
        validation_fraction=float(training_config["data"].get("validation_fraction", 0.025)),
        evaluation_fraction=float(training_config["data"].get("evaluation_fraction", 0.025)),
        seed=int(training_config["data"].get("seed", 0)),
    )
    records = list(evaluation_split[:image_count])
    if len(records) != image_count:
        raise ValueError(f"evaluation split has only {len(records)} records; requested {image_count}")

    model_config = dict(training_config["model"])
    model_config.update({"device": str(device), "load_vae": True, "progress_bar": False})
    adapter = get_visual_adapter(str(model_config["type"]))
    model_load_started = time.perf_counter()
    adapter.load(model_config)
    adapter_name = adapter.name
    model_load_seconds = time.perf_counter() - model_load_started
    checkpoint_load_started = time.perf_counter()
    runtimes, hook_names = load_units(
        training_run,
        plan,
        adapter=adapter,
        device=device,
        sample_count=sample_count,
        sample_seed=sample_seed,
        top_units=top_units,
    )
    checkpoint_load_seconds = time.perf_counter() - checkpoint_load_started
    hook_specs = [adapter.resolve_visual_hook(request.layer, request.hook) for request in plan.activation_requests]

    resolved = {
        **evaluation_config,
        "training_run": str(training_run),
        "training_config_sha256": sha256_file(training_run / "config.yaml"),
        "prompt_path": str(source_prompt_path),
        "prompt_sha256": actual_prompt_sha,
        "evaluation_prompt_ids_sha256": ids_sha256([record.id for record in records]),
        "evaluator_revision": git_commit(Path(__file__).resolve().parents[3]),
        "hook_names": hook_names,
    }
    (output_dir / "config.yaml").write_text(yaml.safe_dump(resolved, sort_keys=False), encoding="utf-8")
    wandb_config = dict(evaluation_config)
    wandb_config["evaluation_source"] = resolved
    wandb_run = init_wandb(wandb_config, run_dir=output_dir)
    wandb_run.define_metric("evaluation/images_processed")
    wandb_run.define_metric("pipeline/*", step_metric="evaluation/images_processed")
    wandb_run.define_metric("units/*", step_metric="evaluation/images_processed")
    wandb_run.log(
        {
            "evaluation/images_processed": 0,
            "job/unit_count": len(runtimes),
            "job/activation_request_count": len(hook_specs),
            "job/model_load_seconds": model_load_seconds,
            "job/checkpoint_load_seconds": checkpoint_load_seconds,
        },
        step=0,
    )

    image_rows: list[dict[str, Any]] = []
    generation_started = time.perf_counter()
    try:
        for start in range(0, image_count, prompt_batch_size):
            batch_records = records[start : start + prompt_batch_size]
            prompts = [record.prompt for record in batch_records]
            generation_seed = int(training_config["data"].get("seed", 0)) + seed_offset + start // prompt_batch_size
            generator = torch.Generator(device=device).manual_seed(generation_seed)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            batch_started = time.perf_counter()
            result = adapter.generate_images_and_capture_visual_activations(
                prompts,
                hook_specs,
                training_config["inference"],
                generator=generator,
                output_type="pil",
            )
            value = result.value
            if not isinstance(value, dict):
                raise TypeError("joint image/activation result must be a mapping")
            images = value["images"]
            activations = value["activations"]
            if len(images) != len(batch_records) or not isinstance(activations, dict):
                raise RuntimeError("joint generation returned inconsistent images or activations")
            current_image_rows: list[dict[str, Any]] = []
            for offset, (record, image) in enumerate(zip(batch_records, images, strict=True)):
                if not isinstance(image, Image.Image):
                    raise TypeError("decoded evaluation output must be a PIL image")
                sample_index = start + offset
                relative_path = Path("images") / f"{sample_index:06d}.jpg"
                image.convert("RGB").save(
                    output_dir / relative_path,
                    format="JPEG",
                    quality=int(protocol.get("jpeg_quality", 90)),
                )
                image_row = {
                    "record_schema": "sae-post-training-image.v1",
                    "sample_index": sample_index,
                    "prompt_id": record.id,
                    "prompt": record.prompt,
                    "generation_seed": generation_seed,
                    "generated_image_id": f"{adapter.name}:{record.id}:{generation_seed}",
                    "image_path": str(relative_path),
                }
                current_image_rows.append(image_row)
                image_rows.append(image_row)
                image.close()

            prepared_hooks = {
                name: flatten_activation(tensor).to(dtype=storage_dtype) for name, tensor in activations.items()
            }
            for runtime in runtimes:
                evaluate_unit_batch(
                    runtime,
                    prepared_hooks[runtime.hook_name],
                    image_count=len(batch_records),
                    sample_start=start,
                    image_rows=current_image_rows,
                    compute_dtype=compute_dtype,
                    sae_batch_size_tokens=sae_batch_size_tokens,
                )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            batch_seconds = time.perf_counter() - batch_started
            processed = start + len(batch_records)
            if processed % int(protocol.get("log_every_images", 80)) == 0 or processed == image_count:
                wandb_run.log(
                    {
                        "evaluation/images_processed": processed,
                        "pipeline/batch_seconds": batch_seconds,
                        "pipeline/images_per_second": len(batch_records) / max(batch_seconds, 1e-12),
                        "pipeline/device_memory_reserved_bytes": (
                            int(torch.cuda.memory_reserved(device)) if device.type == "cuda" else 0
                        ),
                    },
                    step=processed,
                )
            del result, value, images, activations, prepared_hooks

        generation_seconds = time.perf_counter() - generation_started
        unit_rows = [unit_metrics(runtime) for runtime in runtimes]
        evidence_rows: list[dict[str, Any]] = []
        global_feature_indices: list[int] = []
        for runtime in runtimes:
            feature_count = runtime.bundle.sae.config.n_features
            offset = runtime.ordinal * feature_count
            assert runtime.evidence is not None
            evidence_rows.extend(runtime.evidence.rows(unit_id=runtime.spec.id, global_offset=offset))
            global_feature_indices.extend(offset + feature_index for feature_index in runtime.sampled_features)
        write_jsonl(output_dir / "images.jsonl", image_rows)
        write_jsonl(output_dir / "semantic_evidence.jsonl", evidence_rows)
        write_jsonl(output_dir / "unit_metrics.jsonl", unit_rows)

        del adapter
        for runtime in runtimes:
            runtime.bundle.sae.to("cpu")
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        encoder_configs = [VisualEncoderConfig.from_mapping(value) for value in semantic["encoders"]]
        encoders = {config.name: build_visual_encoder(config) for config in encoder_configs}
        token_grid_values = semantic["crop"]["token_grid"]
        semantic_started = time.perf_counter()
        score_rows, semantic_summary = evaluate_semantic_coherence(
            evidence_rows,
            artifact_root=output_dir,
            token_grid=(int(token_grid_values[0]), int(token_grid_values[1])),
            crop_scale=float(semantic["crop"]["scale_in_token_cells"]),
            encoders=encoders,
            top_units=top_units,
            feature_indices=global_feature_indices,
            image_cache_size=int(semantic.get("image_cache_size", 128)),
        )
        semantic_seconds = time.perf_counter() - semantic_started
        rewritten_scores, unit_semantic = semantic_unit_summaries(
            score_rows,
            runtimes,
            encoder_names=[config.name for config in encoder_configs],
        )
        write_jsonl(output_dir / "semantic_feature_scores.jsonl", rewritten_scores)
        for row in unit_rows:
            row["semantic_coherence"] = unit_semantic[row["unit_id"]]
        write_jsonl(output_dir / "unit_metrics.jsonl", unit_rows)

        final_payload: dict[str, Any] = {"evaluation/images_processed": image_count}
        for row in unit_rows:
            prefix = f"units/{row['unit_id']}"
            for key in (
                "model_space_mse",
                "model_space_explained_variance",
                "training_dead_feature_ratio",
                "evaluation_positive_inactive_feature_ratio",
                "evaluation_positive_topk_fill_rate",
            ):
                final_payload[f"{prefix}/{key}"] = row[key]
            for encoder_name, values in row["semantic_coherence"].items():
                final_payload[f"{prefix}/semantic/{encoder_name}/coverage"] = values["eligibility_coverage"]
                if values["macro_mean"] is not None:
                    final_payload[f"{prefix}/semantic/{encoder_name}/mean"] = values["macro_mean"]
        final_payload.update(
            {
                "pipeline/generation_seconds": generation_seconds,
                "pipeline/semantic_seconds": semantic_seconds,
                "pipeline/total_wall_seconds": time.perf_counter() - process_started,
            }
        )
        wandb_run.log(final_payload, step=image_count + 1)

        summary = {
            "record_schema": "sae-post-training-evaluation.v1",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "model": adapter_name,
            "training_run": str(training_run),
            "unit_count": len(unit_rows),
            "image_count": image_count,
            "prompt_ids_sha256": resolved["evaluation_prompt_ids_sha256"],
            "prompt_sha256": actual_prompt_sha,
            "model_load_seconds": model_load_seconds,
            "checkpoint_load_seconds": checkpoint_load_seconds,
            "generation_and_sae_seconds": generation_seconds,
            "semantic_seconds": semantic_seconds,
            "total_wall_seconds": time.perf_counter() - process_started,
            "semantic_summary": semantic_summary,
            "evaluator_revision": resolved["evaluator_revision"],
            "wandb_run_url": getattr(wandb_run, "url", None),
        }
        write_json(output_dir / "summary.json", summary)
        return summary
    finally:
        wandb_run.finish()
