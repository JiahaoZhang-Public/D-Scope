"""Prepare spatial masks, paired SAE selection and teacher calibration on one GPU."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image
from safetensors.torch import load_file

from dscope.bench.environments import load_adapter
from dscope.bench.generate import _tensor_output
from dscope.bench.io import ParallelImageWriter
from dscope.bench.metrics.segmentation import Sam3Segmenter, save_mask
from dscope.bench.schema import load_cases
from dscope.evaluate.report import model_space_input, move_normalizer
from dscope.hooks.resolver import resolve_module_path
from dscope.models.environment import resolve_environment
from dscope.sae.checkpoint import load_checkpoint
from dscope.steering.calibration import CalibrationBatch, calibrate_residual_rms, conditional_rows, seeded_generators
from dscope.steering.generation import adapter_images
from dscope.steering.masks import mask_image_to_token_mask
from scripts.steering_eval.common import (
    BASE_UNIT,
    DATA,
    PROMPTS,
    SOURCE,
    protocol,
    records,
    reference_dir,
    write_json,
    write_table,
)
from scripts.steering_eval.extension_math import select_one_feature


def aliases() -> dict[str, list[str]]:
    path = SOURCE / "configs/paper/steering_benchmark/segmentation_aliases.yaml"
    return dict(yaml.safe_load(path.read_text())["aliases"])


def row_subset(root: Path, shard: int, shards: int, teacher: bool = False) -> list[dict[str, Any]]:
    frame = pd.read_parquet(root / "cases.parquet")
    rows = records(frame.drop_duplicates(["case_id", "seed"]).sort_values(["case_id", "seed"]))
    return rows[shard::shards]


@torch.inference_mode()
def sam2_masks(root: Path, shard: int, shards: int) -> None:
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor, Sam2Model, Sam2Processor

    cfg = {
        "detector_model": "IDEA-Research/grounding-dino-tiny",
        "sam2_model": "facebook/sam2.1-hiera-large",
        "box_threshold": 0.35,
        "text_threshold": 0.25,
    }
    detector = (
        AutoModelForZeroShotObjectDetection.from_pretrained(cfg["detector_model"], local_files_only=False).cuda().eval()
    )
    processor = AutoProcessor.from_pretrained(cfg["detector_model"], local_files_only=False)  # type: ignore[no-untyped-call]
    segmenter = Sam2Model.from_pretrained(cfg["sam2_model"], local_files_only=False).cuda().eval()  # type: ignore[call-arg]
    sam_processor = Sam2Processor.from_pretrained(cfg["sam2_model"], local_files_only=False)
    cases = {c.case_id: c for c in load_cases(SOURCE / "benchmarks/fsgs/benchmark.jsonl")}
    output = root / "sam2-masks"
    output.mkdir(exist_ok=True)
    lookup = aliases()
    rows = []
    for row in row_subset(root, shard, shards):
        path = output / f"{row['case_id']}__s{row['seed']}.png"
        ref = reference_dir(root, row)
        concept = cases[row["case_id"]].region_concept
        with Image.open(ref / "source.png") as im:
            image = im.convert("RGB")
        if path.exists():
            with Image.open(path) as im:
                mask = np.asarray(im.convert("L")) >= 128
            used = concept
        else:
            mask = np.zeros((image.height, image.width), dtype=bool)
            used = concept
            for prompt in [concept, *lookup.get(concept, [])]:
                inputs = processor(images=image, text=prompt.lower().rstrip(".") + ".", return_tensors="pt").to("cuda")
                result = detector(**inputs)
                detections = processor.post_process_grounded_object_detection(
                    result,
                    inputs.input_ids,
                    threshold=cfg["box_threshold"],
                    text_threshold=cfg["text_threshold"],
                    target_sizes=[image.size[::-1]],
                )[0]
                boxes = detections["boxes"].float().cpu().tolist()
                if not boxes:
                    continue
                inputs = sam_processor(images=image, input_boxes=[boxes], return_tensors="pt").to("cuda")
                predicted = segmenter(**inputs, multimask_output=False)
                masks = sam_processor.post_process_masks(  # type: ignore[no-untyped-call]
                    predicted.pred_masks.cpu(), inputs["original_sizes"].cpu()
                )[0]
                mask = masks.reshape(-1, image.height, image.width).any(0).numpy().astype(bool)
                used = prompt
                if mask.any():
                    break
            save_mask(mask, path)
        with Image.open(ref / "mask_source.png") as im:
            sam3 = np.asarray(im.convert("L")) >= 128
        union = mask | sam3
        union_path = output / f"{row['case_id']}__s{row['seed']}__union.png"
        save_mask(union, union_path)
        rows.append(
            {
                "case_id": row["case_id"],
                "seed": row["seed"],
                "prompt": used,
                "sam2_area": float(mask.mean()),
                "sam3_area": float(sam3.mean()),
                "empty": not mask.any(),
                "agreement_iou": float((mask & sam3).sum() / max(1, union.sum())),
            }
        )
        image.close()
    write_table(root / "mask-diagnostics" / f"{shard}.parquet", pd.DataFrame(rows))


@torch.inference_mode()
def rie_selection(root: Path, shard: int, shards: int) -> None:
    environment = resolve_environment(
        protocol(), "sana_student_default", device="cuda", cache_dir=None, local_files_only=False
    )
    adapter = load_adapter(environment)
    bundle = load_checkpoint(DATA / "sae/units" / BASE_UNIT / "best.pt")
    bundle.sae.cuda().eval()
    move_normalizer(bundle, torch.device("cuda"))
    spec = adapter.resolve_visual_hook(14, "block_output")
    module = resolve_module_path(adapter.visual_transformer(), spec.module_path)
    cases = {c.case_id: c for c in load_cases(SOURCE / "benchmarks/fsgs/benchmark.jsonl")}
    allowed = load_file(str(DATA / "indexes/units" / BASE_UNIT / "index.safetensors"))["feature_ids"].long()
    allowed = allowed[allowed != 14251].cuda()
    rows = row_subset(root, shard, shards)
    outputs = []
    for start in range(0, len(rows), 16):
        batch = rows[start : start + 16]
        padded = batch + [batch[-1]] * (16 - len(batch))
        activations = []
        valid = torch.ones(16, dtype=torch.bool)
        for target in (False, True):
            masks = []
            for row in padded:
                with Image.open(
                    reference_dir(root, row) / ("mask_target.png" if target else "mask_source.png")
                ) as image:
                    masks.append(mask_image_to_token_mask(image, token_count=1024, token_grid=(32, 32)))
            masks_tensor = torch.stack(masks).cuda()
            valid &= (masks_tensor.sum(1) >= 2).cpu()
            moments: list[torch.Tensor] = []

            def hook(
                _module: Any,
                _inputs: Any,
                output: object,
                masks_tensor: torch.Tensor = masks_tensor,
                moments: list[torch.Tensor] = moments,
            ) -> None:
                hidden = conditional_rows(_tensor_output(output, spec), 16, environment.uses_cfg)
                means = []
                for value, mask in zip(hidden, masks_tensor, strict=True):
                    if mask.sum() < 2:
                        means.append(torch.zeros(bundle.sae.config.n_features, device="cuda"))
                    else:
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            acts = bundle.sae(model_space_input(bundle.normalizer, value[mask])).acts
                        means.append(acts.float().mean(0))
                moments.append(torch.stack(means))

            handle = module.register_forward_hook(hook)
            try:
                adapter.generate_images(
                    [
                        cases[r["case_id"]].target_prompt if target else cases[r["case_id"]].source_prompt
                        for r in padded
                    ],
                    environment.inference,
                    generator=seeded_generators(adapter.device, [int(r["seed"]) for r in padded]),
                    output_type="latent",
                )
            finally:
                handle.remove()
            assert len(moments) == 2
            activations.append(torch.stack(moments).mean(0))
        for i, row in enumerate(batch):
            result = {"case_id": row["case_id"], "seed": row["seed"], "reference_valid": bool(valid[i])}
            for variant in ("add", "signed"):
                fid, sign, score = select_one_feature(
                    activations[0][i], activations[1][i], allowed, signed=variant == "signed"
                )
                result.update(
                    {f"{variant}_feature": fid if valid[i] else -1, f"{variant}_sign": sign, f"{variant}_score": score}
                )
            outputs.append(result)
    write_table(root / "rie-selection" / f"{shard}.parquet", pd.DataFrame(outputs))


@torch.inference_mode()
def teacher_references(root: Path, shard: int, shards: int) -> None:
    environment = resolve_environment(
        protocol(), "sana_teacher_default", device="cuda", cache_dir=None, local_files_only=False
    )
    adapter = load_adapter(environment)
    cases = {c.case_id: c for c in load_cases(SOURCE / "benchmarks/fsgs/benchmark.jsonl")}
    rows = [r for r in row_subset(root, shard, shards, True) if not (reference_dir(root, r) / "source.png").exists()]
    with ParallelImageWriter(workers=4, compress_level=6) as writer:
        for start in range(0, len(rows), 16):
            batch = rows[start : start + 16]
            padded = batch + [batch[-1]] * (16 - len(batch))
            generated = adapter.generate_images(
                [cases[r["case_id"]].source_prompt for r in padded],
                environment.inference,
                generator=seeded_generators(adapter.device, [int(r["seed"]) for r in padded]),
                output_type="pil",
            )
            images = adapter_images(generated, 16)
            for row, image in zip(batch, images[: len(batch)], strict=True):
                writer.submit(image, reference_dir(root, row) / "source.png")
            for image in images[len(batch) :]:
                image.close()
    write_json(root / "teacher-references" / f"done-{shard}.json", {"complete": True})


def teacher_masks(root: Path, shard: int, shards: int) -> None:
    config = protocol()["evaluation"]["sam3"]
    segmenter = Sam3Segmenter(config["model"], revision=config["revision"], local_files_only=False)
    cases = {c.case_id: c for c in load_cases(SOURCE / "benchmarks/fsgs/benchmark.jsonl")}
    rows = row_subset(root, shard, shards, True)
    rows = [r for r in rows if not (reference_dir(root, r) / "mask_source.png").exists()]
    lookup = aliases()
    for start in range(0, len(rows), 8):
        batch = rows[start : start + 8]
        images = [Image.open(reference_dir(root, row) / "source.png").convert("RGB") for row in batch]
        concepts = [cases[r["case_id"]].region_concept for r in batch]
        masks, _ = segmenter.segment_many_with_fallbacks(
            images, concepts, [lookup.get(c, []) for c in concepts], batch_size=8
        )
        for row, mask, image in zip(batch, masks, images, strict=True):
            save_mask(mask, reference_dir(root, row) / "mask_source.png")
            image.close()
    write_json(root / "teacher-references" / f"masks-{shard}.json", {"complete": True})


def teacher_rms(root: Path) -> None:
    from dscope.data import load_laion_coco_prompts, partition_prompts

    count = 200
    _, validation, _ = partition_prompts(
        load_laion_coco_prompts(PROMPTS), validation_fraction=0.025, evaluation_fraction=0.025, seed=0
    )
    prompts = [record.prompt for record in validation[:count]]
    environment = resolve_environment(
        protocol(), "sana_teacher_default", device="cuda", cache_dir=None, local_files_only=False
    )
    adapter = load_adapter(environment)
    batches = []
    for seed in (0, 1, 2):
        for start in range(0, count, 16):
            values = prompts[start : start + 16]
            batches.append(CalibrationBatch(values + [values[-1]] * (16 - len(values)), [seed] * 16, len(values)))
    calibrate_residual_rms(
        adapter,
        environment,
        batches,
        family="sana",
        layer=14,
        hook_mode="block_output",
        case_count=count,
        seeds=[0, 1, 2],
        output_path=root / "teacher-rms.json",
    )
    # Transfer diagnostics measured on independent calibration activations at every call.
    bundle = load_checkpoint(DATA / "sae/units" / BASE_UNIT / "best.pt")
    bundle.sae.cuda().eval()
    move_normalizer(bundle, torch.device("cuda"))
    spec = adapter.resolve_visual_hook(14, "block_output")
    diagnostics: list[dict[str, Any]] = []

    def hook(_module: Any, _inputs: Any, output: object) -> None:
        raw = conditional_rows(_tensor_output(output, spec), 16, environment.uses_cfg)[:2, ::8]
        raw = raw.reshape(-1, raw.shape[-1])
        target = model_space_input(bundle.normalizer, raw)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            result = bundle.sae(target)
        error = (result.x_hat.float() - target.float()).square().mean()
        diagnostics.append(
            {
                "call": len(diagnostics) + 1,
                "relative_mse": float(error / target.float().square().mean()),
                "active_features": float((result.acts > 0).float().sum(-1).mean()),
            }
        )

    handle = resolve_module_path(adapter.visual_transformer(), spec.module_path).register_forward_hook(hook)
    try:
        with torch.inference_mode():
            adapter.generate_images(
                batches[0].prompts,
                environment.inference,
                generator=seeded_generators(adapter.device, batches[0].seeds),
                output_type="latent",
            )
    finally:
        handle.remove()
    write_json(root / "teacher-transfer.json", diagnostics)
    if len(diagnostics) != 20 or not all(
        np.isfinite(d["relative_mse"]) and d["active_features"] > 0 for d in diagnostics
    ):
        raise RuntimeError("Teacher SAE transfer diagnostics failed")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument(
        "--action", choices=["sam2", "rie", "teacher_references", "teacher_masks", "teacher_rms"], required=True
    )
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=4)
    a = p.parse_args()
    started = time.perf_counter()
    if a.action == "teacher_rms":
        teacher_rms(a.root)
    else:
        functions = {
            "sam2": sam2_masks,
            "rie": rie_selection,
            "teacher_references": teacher_references,
            "teacher_masks": teacher_masks,
        }
        functions[a.action](a.root, a.shard, a.shards)
    write_json(
        a.root / "timings" / f"{a.action}-{a.shard}.json",
        {"action": a.action, "shard": a.shard, "wall_seconds": time.perf_counter() - started},
    )
    print(json.dumps({"action": a.action, "wall_seconds": time.perf_counter() - started}), flush=True)


if __name__ == "__main__":
    main()
