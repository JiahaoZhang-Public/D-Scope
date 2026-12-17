"""Measure where Oracle Prompt, Oracle Dense and D-Scope edits change the image.

Oracle Prompt regenerates the whole image from the target prompt, whereas Oracle Dense
and D-Scope steer only the masked tokens. This stage reuses the scored images of the
evaluation campaign and generates nothing. For every valid case and seed it measures, on
the same 12-pixel-dilated outside region as LPIPS-out and MSE-out:

* ``outside_change_share``: the fraction of the image's total squared pixel change that
  lies outside the edit region (0 for a perfectly local edit; a spatially uniform change
  gives the outside area fraction, reported as ``outside_area``);
* ``outside_changed_fraction``: the fraction of outside pixels whose mean absolute RGB
  change exceeds ``CHANGE_THRESHOLD``.

It then selects one seed-0 case per category and context regime with the fixed rule of
``select_cases`` and writes downsampled images and change maps for plotting.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from PIL import Image

from dscope.bench.metrics.masks import dilate
from dscope.bench.schema import load_cases
from scripts.steering_eval.common import BASE_UNIT, DATA, SOURCE, image_path, records, write_json

# label -> (method, selection) in the campaign's per-case table
METHODS = {
    "prompt": ("prompt_rewrite", "oracle_reference"),
    "dense": ("dense", "oracle_reference"),
    "contrastive": (f"sae__{BASE_UNIT}__contrastive", "heldout_global"),
}
OUTSIDE_DILATION_PX = 12  # identical to the LPIPS-out / MSE-out region
CHANGE_THRESHOLD = 0.1  # mean absolute RGB change on [0, 1]
EXPORT_SIZE = 512
METRICS = ["rho", "feature_id", "region_delta", "clip_delta", "lpips_out", "mse_out", "psnr_out"]


def locality(source: NDArray[np.float32], edited: NDArray[np.float32], outside: NDArray[np.bool_]) -> dict[str, float]:
    """Locality measures of one edit; images are HxWx3 on [0, 1], ``outside`` is HxW."""
    difference = edited - source
    squared = (difference**2).mean(axis=2)
    absolute = np.abs(difference).mean(axis=2)
    total = float(squared.sum(dtype=np.float64))
    nan = float("nan")
    return {
        "outside_area": float(outside.mean()),
        "mse_out_recomputed": float(squared[outside].mean(dtype=np.float64)) if outside.any() else nan,
        "outside_change_share": float(squared[outside].sum(dtype=np.float64)) / total if total > 0 else nan,
        "outside_changed_fraction": float((absolute[outside] > CHANGE_THRESHOLD).mean()) if outside.any() else nan,
        "inside_changed_fraction": float((absolute[~outside] > CHANGE_THRESHOLD).mean()) if (~outside).any() else nan,
    }


def _rgb(path: Path) -> NDArray[np.float32]:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.float32) / np.float32(255)


def _reference(case_id: str, seed: int) -> Path:
    return DATA / f"references/seed-{seed}/references" / case_id / f"seed{seed}"


def _outside(reference: Path) -> NDArray[np.bool_]:
    with Image.open(reference / "mask_source.png") as image:
        mask = np.asarray(image.convert("L")) >= 128
    return ~dilate(mask, OUTSIDE_DILATION_PX)


def measure(task: dict[str, Any]) -> list[dict[str, Any]]:
    reference = _reference(task["case_id"], task["seed"])
    source = _rgb(reference / "source.png")
    outside = _outside(reference)
    return [
        {"case_id": task["case_id"], "seed": task["seed"], "label": label, **locality(source, _rgb(Path(p)), outside)}
        for label, p in task["paths"].items()
    ]


def wide_table(per_case: pd.DataFrame, root: Path) -> pd.DataFrame:
    """One row per valid (case, seed) with ``{label}_{metric}`` columns and image paths."""
    parts = []
    for label, (method, selection) in METHODS.items():
        part = per_case[(per_case["method"] == method) & (per_case["selection"] == selection)]
        part = part[part["lpips_out"].notna()].copy()
        assert part.set_index(["case_id", "seed"]).index.is_unique, label
        part[f"{label}_path"] = [str(image_path(root, row)) for row in records(part)]
        keep = ["case_id", "seed", "topic", "difficulty", f"{label}_path"]
        parts.append(part[keep + METRICS].rename(columns={m: f"{label}_{m}" for m in METRICS}))
    wide = parts[0]
    for part in parts[1:]:
        wide = wide.merge(part, on=["case_id", "seed", "topic", "difficulty"], how="inner", validate="one_to_one")
    return wide.sort_values(["case_id", "seed"]).reset_index(drop=True)


def select_cases(wide: pd.DataFrame, max_rho: float = 0.5, min_outside_area: float = 0.4) -> pd.DataFrame:
    """Pick one seed-0 case per (topic, difficulty) stratum by a rule fixed before plotting.

    Eligible cases have valid scores for all three methods, an Oracle Dense strength of at
    most ``max_rho``, a positive CLIP-L gain for both oracles, and an outside region that
    covers at least ``min_outside_area`` of the image. Within each stratum the case whose
    Prompt-minus-Dense LPIPS-out gap is closest to the stratum median is chosen (ties: the
    smaller case id), so the examples are typical of the stratum rather than its extremes.
    """
    eligible = wide[
        (wide["seed"] == 0)
        & (wide["dense_rho"] <= max_rho)
        & (wide["prompt_clip_delta"] > 0)
        & (wide["dense_clip_delta"] > 0)
        & (wide["prompt_outside_area"] >= min_outside_area)
    ].copy()
    eligible["gap"] = eligible["prompt_lpips_out"] - eligible["dense_lpips_out"]
    chosen = []
    for _, group in eligible.groupby(["topic", "difficulty"], sort=True):
        distance = (group["gap"] - group["gap"].median()).abs()
        ranked = group.assign(distance=distance).sort_values(["distance", "case_id"])
        chosen.append(
            ranked.iloc[0].to_dict() | {"stratum_eligible": len(group), "stratum_median_gap": group["gap"].median()}
        )
    return pd.DataFrame(chosen)


def _change_map(source: NDArray[np.float32], edited: NDArray[np.float32]) -> Image.Image:
    change = np.abs(edited - source).mean(axis=2)
    image = Image.fromarray(np.round(change * 255).astype(np.uint8), mode="L")
    return image.resize((EXPORT_SIZE, EXPORT_SIZE), Image.Resampling.BOX)


def export_cases(selected: pd.DataFrame, out: Path) -> None:
    cases = {case.case_id: case for case in load_cases(SOURCE / "benchmarks/fsgs/benchmark.jsonl")}
    rows = []
    for row in records(selected):
        case_id = str(row["case_id"])
        destination = out / "examples" / case_id
        destination.mkdir(parents=True, exist_ok=True)
        reference = _reference(case_id, 0)
        source = _rgb(reference / "source.png")
        with Image.open(reference / "mask_source.png") as mask:
            mask.convert("L").save(destination / "mask.png")
        with Image.open(reference / "source.png") as image:
            image.convert("RGB").resize((EXPORT_SIZE, EXPORT_SIZE), Image.Resampling.LANCZOS).save(
                destination / "source.png"
            )
        for label in METHODS:
            path = Path(row[f"{label}_path"])
            with Image.open(path) as image:
                image.convert("RGB").resize((EXPORT_SIZE, EXPORT_SIZE), Image.Resampling.LANCZOS).save(
                    destination / f"{label}.png"
                )
            _change_map(source, _rgb(path)).save(destination / f"change_{label}.png")
        case = cases[case_id]
        rows.append(
            {
                "source_prompt": case.source_prompt,
                "target_prompt": case.target_prompt,
                "target_concept": case.target_concept,
                "region_concept": case.region_concept,
                **{k: v for k, v in row.items() if not k.endswith("_path")},
            }
        )
    pd.DataFrame(rows).to_csv(out / "examples" / "cases.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True, help="completed evaluation campaign root")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()
    per_case = pd.read_parquet(args.root / "results/per_case.parquet")
    wide = wide_table(per_case, args.root)
    tasks = [
        {"case_id": r["case_id"], "seed": int(r["seed"]), "paths": {k: r[f"{k}_path"] for k in METHODS}}
        for r in records(wide)
    ]
    with ProcessPoolExecutor(args.workers) as pool:
        measured = pd.DataFrame([row for rows in pool.map(measure, tasks, chunksize=8) for row in rows])
    for label in METHODS:
        part = measured[measured["label"] == label].drop(columns="label")
        part = part.rename(columns={c: f"{label}_{c}" for c in part.columns if c not in ("case_id", "seed")})
        wide = wide.merge(part, on=["case_id", "seed"], how="left", validate="one_to_one")
        mismatch = (wide[f"{label}_mse_out_recomputed"] - wide[f"{label}_mse_out"]).abs().max()
        assert mismatch < 1e-6, f"{label}: recomputed MSE-out differs by {mismatch}"
    args.out.mkdir(parents=True, exist_ok=True)
    wide.drop(columns=[f"{k}_path" for k in METHODS]).to_csv(args.out / "per_case_locality.csv", index=False)
    selected = select_cases(wide)
    export_cases(selected, args.out)
    write_json(
        args.out / "summary.json",
        {
            "pairs": len(wide),
            "cases": int(wide["case_id"].nunique()),
            "seeds": sorted(int(s) for s in wide["seed"].unique()),
            "selected": selected["case_id"].tolist(),
            "change_threshold": CHANGE_THRESHOLD,
            "outside_dilation_px": OUTSIDE_DILATION_PX,
            "medians": {
                f"{k}_{m}": float(wide[f"{k}_{m}"].median())
                for k in METHODS
                for m in ("lpips_out", "outside_change_share", "outside_changed_fraction")
            },
        },
    )
    print(json.dumps({"pairs": len(wide), "selected": selected["case_id"].tolist()}), flush=True)


if __name__ == "__main__":
    main()
