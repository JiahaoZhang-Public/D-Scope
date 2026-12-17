"""Independent H/14 verification on predeclared cases and shared pixels."""

from __future__ import annotations

import argparse
import gc
from pathlib import Path

import numpy as np
import open_clip
import pandas as pd
import torch
from PIL import Image

from dscope.bench.data import load_benchmark
from dscope.bench.metrics.masks import bbox_with_margin
from scripts.steering_eval.common import image_path, records, reference_dir, write_table


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--task", required=True)
    a = p.parse_args()
    frame = pd.read_parquet(a.root / "tasks" / f"{a.task}.parquet")
    cases = {case.case_id: case for case in load_benchmark()}
    output = [{"image_key": row["image_key"], "clip_h_delta": None, "dfn_delta": None} for row in records(frame)]
    for name, tag, column in [("ViT-H-14", "laion2b_s32b_b79k", "clip_h_delta"), ("ViT-H-14", "dfn5b", "dfn_delta")]:
        model, _, preprocess = open_clip.create_model_and_transforms(
            name, pretrained=tag, force_quick_gelu=tag == "dfn5b", device="cuda", precision="bf16"
        )
        model.eval()
        tokenizer = open_clip.get_tokenizer(name)
        for start in range(0, len(frame), 32):
            rows = records(frame.iloc[start : start + 32])
            crops = []
            texts = []
            positions = []
            for offset, row in enumerate(rows):
                directory = reference_dir(a.root, row)
                with Image.open(directory / "mask_source.png") as im:
                    mask = np.asarray(im.convert("L")) >= 128
                if not mask.any():
                    continue
                box = bbox_with_margin(mask, 0.15)
                for path in [directory / "source.png", image_path(a.root, row)]:
                    with Image.open(path) as image:
                        crops.append(image.convert("RGB").crop(box))
                texts.append(cases[row["case_id"]].target_concept)
                positions.append(start + offset)
            if not crops:
                continue
            with torch.inference_mode():
                features = model.encode_image(
                    torch.stack([preprocess(im) for im in crops]).cuda().to(torch.bfloat16), normalize=True
                ).float()
                text = model.encode_text(tokenizer(texts).cuda(), normalize=True).float()
                values = ((features[1::2] - features[::2]) * text).sum(-1).cpu().tolist()
            for position, value in zip(positions, values, strict=True):
                assert np.isfinite(value)
                output[position][column] = value
            for crop in crops:
                crop.close()
        del model
        gc.collect()
        torch.cuda.empty_cache()
    write_table(a.root / "metrics-extra" / f"{a.task}.parquet", pd.DataFrame(output))


if __name__ == "__main__":
    main()
