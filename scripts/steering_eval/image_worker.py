"""Generate frozen feature/strength requests and score their shared lossless cache."""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import open_clip
import pandas as pd
import torch
from PIL import Image

from dscope.bench.environments import load_adapter
from dscope.bench.generate import generate_dense_conditions
from dscope.bench.io import ParallelImageWriter, valid_png
from dscope.bench.metrics.masks import bbox_with_margin, dilate
from dscope.bench.metrics.preservation import LpipsOutside
from dscope.bench.metrics.region_score import SiglipScorer, batched_region_deltas
from dscope.bench.schema import load_cases
from dscope.models.environment import resolve_environment
from dscope.sae.checkpoint import load_checkpoint
from dscope.steering.calibration import load_residual_rms
from dscope.steering.masks import mask_image_to_token_mask
from scripts.steering_eval.common import (
    DATA,
    SIGLIP,
    SIGLIP_REVISION,
    SOURCE,
    image_path,
    protocol,
    records,
    reference_dir,
    write_table,
)
from scripts.steering_eval.extension_math import timing_steps
from scripts.steering_eval.temporal_generation import generate_timed


def pixel_metrics(
    source: np.ndarray[Any, Any], edited: np.ndarray[Any, Any], outside: np.ndarray[Any, Any]
) -> tuple[float, float]:
    if not outside.any():
        return float("nan"), float("nan")
    error = (source.astype(np.float32) / 255 - edited.astype(np.float32) / 255) ** 2
    mse = float(error[outside].mean())
    return mse, float("inf") if mse == 0 else float(-10 * np.log10(mse))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--score-only", action="store_true")
    parser.add_argument("--union-roi", action="store_true")
    args = parser.parse_args()
    root = args.root
    started = time.perf_counter()
    requests = records(pd.read_parquet(root / "tasks" / f"{args.task}.parquet"))
    assert requests and len({row["unit"] for row in requests}) == 1
    cases = {case.case_id: case for case in load_cases(SOURCE / "benchmarks/fsgs/benchmark.jsonl")}
    cfg = protocol()
    environment_id = requests[0].get("environment", "sana_student_default")
    environment = resolve_environment(cfg, environment_id, device="cuda", cache_dir=None, local_files_only=False)
    scales = load_residual_rms(
        root / "teacher-rms.json"
        if environment_id == "sana_teacher_default"
        else DATA / "calibration/residual-rms.json",
        environment=environment,
        layer=14,
        hook_mode="block_output",
    )
    siglip = SiglipScorer(SIGLIP, revision=SIGLIP_REVISION, local_files_only=False)
    lpips = LpipsOutside()
    clip, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-L-14", pretrained="openai", force_quick_gelu=True, device="cuda", precision="bf16"
    )
    clip.eval()
    tokenizer = open_clip.get_tokenizer("ViT-L-14")
    refs: dict[tuple[str, int], dict[str, Any]] = {}
    output = []

    def reference(row: dict[str, Any]) -> dict[str, Any]:
        key = (str(row["case_id"]), int(row["seed"]))
        if key not in refs:
            directory = reference_dir(root, row)
            with Image.open(directory / "source.png") as im:
                source = im.convert("RGB")
            mask_path = directory / "mask_source.png"
            if args.union_roi:
                mask_path = root / "sam2-masks" / f"{key[0]}__s{key[1]}__union.png"
            with Image.open(mask_path) as im:
                token_mask = mask_image_to_token_mask(im, token_count=1024, token_grid=(32, 32))
                mask = np.asarray(im.convert("L")) >= 128
            refs[key] = {"source": source, "mask": mask, "tokens": token_mask, "active": bool(token_mask.sum() >= 2)}
            if mask.any():
                refs[key].update(box=bbox_with_margin(mask, 0.15), outside=~dilate(mask, 12))
        return refs[key]

    def score(rows: list[dict[str, Any]], images: list[Any], active_values: list[bool] | None = None) -> None:
        active = []
        metrics = []
        for i, (row, image) in enumerate(zip(rows, images, strict=True)):
            ref = reference(row)
            valid = ref["active"] if active_values is None else active_values[i] and ref["active"]
            valid = valid and bool(ref.get("outside", np.zeros(1, dtype=bool)).any())
            metric = {
                "image_key": row["image_key"],
                "case_id": row["case_id"],
                "seed": int(row["seed"]),
                "active_mask": bool(valid),
                "intervention_failed": bool(row.get("intervention_failed", False)),
                "region_delta": None,
                "clip_delta": None,
                "lpips_out": None,
                "mse_out": None,
                "psnr_out": None,
            }
            metrics.append(metric)
            if valid and ref["mask"].any():
                active.append((i, ref, image, cases[row["case_id"]].target_concept))
        if active:
            sources = [a[1]["source"] for a in active]
            edits = [a[2] for a in active]
            boxes = [a[1]["box"] for a in active]
            texts = [a[3] for a in active]
            deltas = batched_region_deltas(siglip, sources, edits, boxes, texts, batch_size=64)
            preservation = lpips.outside_lpips_many(sources, edits, [a[1]["outside"] for a in active], batch_size=16)
            crops = [im.crop(box) for src, edit, box in zip(sources, edits, boxes, strict=True) for im in (src, edit)]
            with torch.inference_mode():
                feats = clip.encode_image(
                    torch.stack([preprocess(im) for im in crops]).cuda().to(torch.bfloat16), normalize=True
                ).float()
                text = clip.encode_text(tokenizer(texts).cuda(), normalize=True).float()
                clip_delta = ((feats[1::2] - feats[::2]) * text).sum(-1).cpu().tolist()
            for crop in crops:
                crop.close()
            for j, (i, ref, image, _) in enumerate(active):
                mse, psnr = pixel_metrics(np.asarray(ref["source"]), np.asarray(image), ref["outside"])
                assert all(np.isfinite(v) for v in [deltas[j], preservation[j], clip_delta[j], mse])
                metrics[i].update(
                    region_delta=deltas[j],
                    clip_delta=clip_delta[j],
                    lpips_out=preservation[j],
                    mse_out=mse,
                    psnr_out=psnr,
                )
        output.extend(metrics)

    unit = str(requests[0]["unit"])
    with ParallelImageWriter(workers=4, compress_level=6) as writer:
        if unit == "dense":
            assert (
                len({int(row["seed"]) for row in requests}) == 1 and len({float(row["rho"]) for row in requests}) == 1
            )
            seed = int(requests[0]["seed"])
            rho = float(requests[0]["rho"])
            lookup = {row["case_id"]: row for row in requests}

            def callback(condition: str, metadata: Sequence[Mapping[str, Any]], images: Sequence[Any]) -> None:
                rows = [lookup[row["case_id"]] for row in metadata]
                score(rows, list(images), [bool(row["active_mask"]) for row in metadata])
                for row, image in zip(rows, images, strict=True):
                    writer.submit(image.copy(), image_path(root, row))

            generate_dense_conditions(
                cfg,
                environment,
                [cases[row["case_id"]] for row in requests],
                output_root=root / "native-dense" / args.task,
                references_root=DATA / f"references/seed-{seed}",
                seeds=[seed],
                strengths=[rho],
                residual_rms_by_step=scales,
                batch_callback=callback,
                write_images=False,
            )
        else:
            adapter = None
            bundle = None
            directions = None
            for start in range(0, len(requests), 16):
                rows = requests[start : start + 16]
                images: list[Any] = [None] * len(rows)
                missing = []
                for i, row in enumerate(rows):
                    path = image_path(root, row)
                    if valid_png(path):
                        with Image.open(path) as image:
                            images[i] = image.convert("RGB")
                    else:
                        missing.append(i)
                if missing:
                    if args.score_only or unit in ("no_intervention", "prompt_rewrite"):
                        raise FileNotFoundError("Missing reference anchor")
                    if adapter is None:
                        adapter = load_adapter(environment)
                        bundle = load_checkpoint(DATA / "sae/units" / unit / "best.pt")
                        assert bundle.metadata["unit_id"] == unit
                        directions = bundle.sae.decoder_directions().float().cpu()
                    assert bundle is not None and directions is not None
                    pending = [rows[i] for i in missing]
                    padded = pending + [pending[-1]] * (16 - len(pending))
                    token_masks = []
                    for row in padded:
                        if row.get("mask_id") in ("none", "none_norm_matched"):
                            token_masks.append(torch.ones(1024, dtype=torch.bool))
                        elif row.get("mask_id") == "sam2":
                            with Image.open(root / "sam2-masks" / f"{row['case_id']}__s{row['seed']}.png") as im:
                                token_masks.append(mask_image_to_token_mask(im, token_count=1024, token_grid=(32, 32)))
                        else:
                            token_masks.append(reference(row)["tokens"])
                    masks = torch.stack(token_masks)
                    active = (masks.sum(1) >= 2) & torch.tensor([int(row["feature_id"]) >= 0 for row in padded])
                    strength = torch.tensor([float(row["rho"]) for row in padded]) * active
                    for j, row in enumerate(padded):
                        if row.get("mask_id") == "none_norm_matched":
                            strength[j] *= (reference(row)["tokens"].sum().float() / 1024).sqrt()
                    ids = torch.tensor([max(0, int(row["feature_id"])) for row in padded])
                    signs = torch.tensor([int(row.get("direction_sign", 1)) for row in padded])
                    schedules = {str(row.get("schedule", "all")) for row in padded}
                    assert len(schedules) == 1
                    generated, reports = generate_timed(
                        adapter,
                        environment,
                        prompts=[cases[row["case_id"]].source_prompt for row in padded],
                        seeds=[int(row["seed"]) for row in padded],
                        directions=directions[ids] * signs[:, None],
                        normalizer=bundle.normalizer,
                        token_masks=masks,
                        rho=strength,
                        reference_l2=scales,
                        active_steps=timing_steps(schedules.pop(), int(environment.inference["num_inference_steps"])),
                    )
                    for row, mask, report in zip(pending, masks, reports, strict=False):
                        row["intervention_failed"] = bool(mask.sum() < 2 or int(row["feature_id"]) < 0)
                        row["selected_tokens"] = int(mask.sum())
                        row["actual_delta_l2_by_step"] = report["actual_delta_l2_by_step"]
                    for i, image in zip(missing, generated[: len(pending)], strict=True):
                        images[i] = image
                    for image in generated[len(pending) :]:
                        image.close()
                    assert all(float(report["relative_l2_error_max"]) < 0.02 for report in reports)
                score(rows, images)
                for i, image in enumerate(images):
                    if i in missing:
                        writer.submit(image, image_path(root, rows[i]))
                    else:
                        image.close()
    for ref in refs.values():
        ref["source"].close()
    frame = pd.DataFrame(output)
    assert len(frame) == len(requests) and frame["image_key"].is_unique
    write_table(root / ("metrics-union" if args.union_roi else "metrics") / f"{args.task}.parquet", frame)
    if any("actual_delta_l2_by_step" in row for row in requests):
        write_table(root / "interventions" / f"{args.task}.parquet", pd.DataFrame(requests))
    print(
        json.dumps(
            {
                "task": args.task,
                "rows": len(frame),
                "wall_seconds": time.perf_counter() - started,
                "peak_vram_gb": torch.cuda.max_memory_allocated() / 1e9,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
