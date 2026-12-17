"""Compose separately retrieved SAE features: two on one region, or one on each of two regions.

One GPU process runs every stage for the cases of ``configs/steering_eval/multi_edit_cases.yaml``:

1. source images (the steering path with zero strength) and SAM 3 region masks;
2. contrastive top-1 retrieval (target minus region word) on the reference SAE's visual
   index, with the feature cards of the retrieved features;
3. every edit alone and every strength combination, one relative-L2 hook per edit applied
   in sequence on the same block (for Mean-center SAEs the raw direction does not depend on
   the activations, so the result is the exact sum of the edits);
4. per-target region SigLIP 2 and CLIP-L gains and LPIPS-out outside all edited regions,
   the selected combination per case and seed, and review sheets.
"""

from __future__ import annotations

import argparse
import io
import itertools
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import yaml
from PIL import Image, ImageDraw
from safetensors.torch import load_file

from dscope.bench.environments import load_adapter
from dscope.bench.metrics.masks import bbox_with_margin, dilate
from dscope.bench.metrics.preservation import LpipsOutside
from dscope.bench.metrics.region_score import SiglipScorer, batched_region_deltas
from dscope.bench.metrics.segmentation import Sam3Segmenter
from dscope.models.environment import resolve_environment
from dscope.retrieval.text import SiglipTextEncoder
from dscope.sae.checkpoint import load_checkpoint
from dscope.steering.calibration import load_residual_rms
from dscope.steering.generation import generate_composed_batch
from dscope.steering.masks import mask_image_to_token_mask
from scripts.steering_eval.common import (
    BASE_UNIT,
    CATALOG,
    DATA,
    SIGLIP,
    SIGLIP_REVISION,
    SOURCE,
    protocol,
    records,
    write_json,
    write_table,
)
from scripts.steering_eval.retrieval_stage import retrieve

BATCH = 16  # the benchmark's fixed generation batch
SAM3_REVISION = "3c879f39826c281e95690f02c7821c4de09afae7"
ALIASES = SOURCE / "configs/paper/steering_benchmark/segmentation_aliases.yaml"
OUTSIDE_DILATION_PX = 12


def conditions(strengths: Sequence[float], edits: int = 2) -> list[tuple[float, ...]]:
    """Strength tuples: the unsteered source, each edit alone, then every combination."""
    zero = (0.0,) * edits
    alone = [tuple(r if i == k else 0.0 for i in range(edits)) for k in range(edits) for r in strengths]
    return [zero, *alone, *itertools.product(strengths, repeat=edits)]


def condition_name(rhos: Sequence[float]) -> str:
    return "r" + "_".join(f"{r:g}".replace(".", "p") for r in rhos)


MIN_SIGLIP, MIN_CLIP = 0.02, 0.01  # per-target gains at which an edit counts as registered


def select(frame: pd.DataFrame) -> pd.DataFrame:
    """Per case and seed, the weakest combination at which both edits register.

    An edit registers when its target's region SigLIP 2 gain is at least ``MIN_SIGLIP`` and its CLIP-L gain at
    least ``MIN_CLIP``. Among combinations where both register, the smallest total strength is chosen (ties:
    lower LPIPS-out); such a case-seed is a success. Otherwise the case-seed fails and reports the combination
    with the largest smaller SigLIP 2 gain.
    """
    combined = frame[(frame["rho_1"] > 0) & (frame["rho_2"] > 0)].copy()
    combined["min_siglip"] = combined[["siglip_1", "siglip_2"]].min(axis=1)
    combined["min_clip"] = combined[["clip_1", "clip_2"]].min(axis=1)
    combined["total_rho"] = combined["rho_1"] + combined["rho_2"]
    combined["success"] = (combined["min_siglip"] >= MIN_SIGLIP) & (combined["min_clip"] >= MIN_CLIP)
    keys = ["case_id", "seed"]
    passed = combined[combined["success"]].sort_values([*keys, "total_rho", "lpips_out"])
    passed = passed.groupby(keys, sort=True).head(1)
    done = set(map(tuple, passed[keys].to_numpy().tolist()))
    failed = combined[[tuple(k) not in done for k in combined[keys].to_numpy().tolist()]]
    failed = failed.sort_values([*keys, "min_siglip", "lpips_out"], ascending=[True, True, False, True])
    chosen = pd.concat([passed, failed.groupby(keys, sort=True).head(1)], ignore_index=True)
    return chosen.sort_values(keys).reset_index(drop=True)


def padded(rows: list[Any]) -> list[Any]:
    return rows + [rows[-1]] * (BATCH - len(rows))


def outline(image: Image.Image, masks: Sequence[np.ndarray], size: int) -> Image.Image:
    """Downsampled copy with the mask borders drawn (white, then cyan)."""
    small = image.convert("RGB").resize((size, size), Image.Resampling.LANCZOS)
    pixels = np.asarray(small).copy()
    for mask, color in zip(masks, [(255, 255, 255), (0, 220, 255)], strict=False):
        m = np.asarray(Image.fromarray(mask.astype(np.uint8) * 255).resize((size, size), Image.Resampling.NEAREST)) > 0
        border = m & dilate(~m, 2)
        pixels[border] = color
    return Image.fromarray(pixels)


def card_tiles(card: Image.Image, count: int = 3, grid: int = 8) -> list[Image.Image]:
    """The first ``count`` cells of a feature card's top-activation grid."""
    cell = card.width // grid
    return [card.crop((i * cell, 0, (i + 1) * cell, cell)) for i in range(count)]


def export(out: Path, picks: Sequence[str], size: int = 512) -> None:
    """Figure assets of ``CASE:SEED`` (the rule's combination) or ``CASE:SEED:RHO1:RHO2`` picks."""
    settings = json.loads((out / "settings.json").read_text())
    cases = {c["id"]: c for c in settings["cases"]}
    chosen = pd.read_csv(out / "selected.csv")
    metrics = pd.read_parquet(out / "metrics.parquet")
    retrieval = pd.read_csv(out / "retrieval.csv")
    rows = []
    for pick in picks:
        case_id, seed_text, *requested_strengths = pick.split(":")
        seed = int(seed_text)
        case = cases[case_id]
        if requested_strengths:
            condition = metrics[
                (metrics["case_id"] == case_id)
                & (metrics["seed"] == seed)
                & np.isclose(metrics["rho_1"], float(requested_strengths[0]))
                & np.isclose(metrics["rho_2"], float(requested_strengths[1]))
            ]
            row = condition.iloc[0].to_dict()
            row["chosen_by"] = "inspection"
        else:
            row = chosen[(chosen["case_id"] == case_id) & (chosen["seed"] == seed)].iloc[0].to_dict()
            row["chosen_by"] = "rule"
        rule = chosen[(chosen["case_id"] == case_id) & (chosen["seed"] == seed)].iloc[0]
        row["rule_rho_1"], row["rule_rho_2"], row["rule_success"] = rule["rho_1"], rule["rho_2"], bool(rule["success"])
        destination = out / "export" / f"{case_id}_s{seed}"
        destination.mkdir(parents=True, exist_ok=True)
        tiles = {"source": (0.0, 0.0), "edit1": (row["rho_1"], 0.0), "edit2": (0.0, row["rho_2"])}
        tiles["both"] = (row["rho_1"], row["rho_2"])
        for name, rhos in tiles.items():
            with Image.open(out / "images" / case_id / f"s{seed}" / f"{condition_name(rhos)}.png") as image:
                image.convert("RGB").resize((size, size), Image.Resampling.LANCZOS).save(destination / f"{name}.png")
        for k, edit in enumerate(case["edits"]):
            with Image.open(out / "masks" / case_id / f"s{seed}" / f"{edit['region']}.png") as image:
                image.convert("L").save(destination / f"mask{k + 1}.png")
            match = retrieval[(retrieval["case_id"] == case_id) & (retrieval["edit"] == k + 1)].iloc[0]
            row[f"feature_{k + 1}"] = int(match["feature_id"])
            row[f"region_{k + 1}"] = edit["region"]
            row[f"target_{k + 1}"] = edit["target"]
            with Image.open(out / "cards" / f"f{int(match['feature_id'])}.png") as card:
                for i, tile in enumerate(card_tiles(card.convert("RGB"))):
                    tile.save(destination / f"evidence{k + 1}_{i + 1}.png")
        row["prompt"] = case["prompt"]
        rows.append(row)
    pd.DataFrame(rows).to_csv(out / "export" / "cases.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cases", type=Path, default=SOURCE / "configs/steering_eval/multi_edit_cases.yaml")
    parser.add_argument("--export", nargs="*", metavar="CASE:SEED", help="only export figure assets of these picks")
    parser.add_argument("--prepare-only", action="store_true", help="stop after sources, masks, retrieval and cards")
    args = parser.parse_args()
    out: Path = args.out
    if args.export:
        if not any((out / "cards").glob("*.png")):
            raise SystemExit("Export requires the feature-card shards. See scripts/README.md.")
        export(out, args.export)
        return
    spec_file = yaml.safe_load(args.cases.read_text())
    cases = spec_file["cases"]
    seeds = [int(s) for s in spec_file["seeds"]]
    strengths = [float(r) for r in spec_file["strengths"]]
    for case in cases:
        assert len(case["edits"]) == 2, case["id"]
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "settings.json", {"unit": BASE_UNIT, "cases": cases, "seeds": seeds, "strengths": strengths})

    cfg = protocol()
    environment = resolve_environment(
        cfg, "sana_student_default", device="cuda", cache_dir=None, local_files_only=False
    )
    adapter = load_adapter(environment)
    bundle = load_checkpoint(DATA / "sae/units" / BASE_UNIT / "best.pt")
    assert bundle.metadata["unit_id"] == BASE_UNIT and bundle.normalizer.config.type == "mean_center"
    directions = bundle.sae.decoder_directions().float().cpu()
    scales = load_residual_rms(
        DATA / "calibration/residual-rms.json", environment=environment, layer=14, hook_mode="block_output"
    )
    spec = adapter.resolve_visual_hook(14, "block_output")
    image_dir = out / "images"

    def path(case_id: str, seed: int, rhos: Sequence[float]) -> Path:
        return image_dir / case_id / f"s{seed}" / f"{condition_name(rhos)}.png"

    # 1. sources (zero strength through the same steering path)
    pairs = [(case, seed) for case in cases for seed in seeds]
    missing = [(c, s) for c, s in pairs if not path(c["id"], s, (0.0, 0.0)).exists()]
    for start in range(0, len(missing), BATCH):
        sources = missing[start : start + BATCH]
        rows = padded(sources)
        images = generate_composed_batch(
            adapter,
            environment,
            spec,
            prompts=[c["prompt"] for c, _ in rows],
            seeds=[s for _, s in rows],
            edits=[],
            normalizer=bundle.normalizer,
            reference_l2=scales,
        )
        for (case, seed), image in zip(sources, images, strict=False):
            path(case["id"], seed, (0.0, 0.0)).parent.mkdir(parents=True, exist_ok=True)
            image.save(path(case["id"], seed, (0.0, 0.0)))

    def source(case_id: str, seed: int) -> Image.Image:
        with Image.open(path(case_id, seed, (0.0, 0.0))) as image:
            return image.convert("RGB")

    # 2. SAM 3 masks for every region word
    aliases = yaml.safe_load(ALIASES.read_text())["aliases"]
    mask_dir = out / "masks"
    regions = sorted(
        (cid, s, r)
        for cid, s, r in {(c["id"], s, e["region"]) for c, s in pairs for e in c["edits"]}
        if not (mask_dir / cid / f"s{s}" / f"{r}.png").exists()
    )
    if regions:
        segmenter = Sam3Segmenter(revision=SAM3_REVISION, score_threshold=0.5, local_files_only=False)
        masks, used = segmenter.segment_many_with_fallbacks(
            [source(cid, s) for cid, s, _ in regions],
            [r for *_, r in regions],
            [aliases.get(r, []) for *_, r in regions],
            batch_size=8,
        )
        for (cid, s, r), region_mask, prompt in zip(regions, masks, used, strict=True):
            (mask_dir / cid / f"s{s}").mkdir(parents=True, exist_ok=True)
            Image.fromarray(region_mask.astype(np.uint8) * 255).save(mask_dir / cid / f"s{s}" / f"{r}.png")
            if prompt != r:
                print(f"SAM 3 fallback {cid} s{s}: {r} -> {prompt}", flush=True)
        del segmenter
        torch.cuda.empty_cache()

    def mask(case_id: str, seed: int, region: str) -> np.ndarray:
        with Image.open(mask_dir / case_id / f"s{seed}" / f"{region}.png") as image:
            return np.asarray(image.convert("L")) >= 128

    def token_mask(case_id: str, seed: int, region: str) -> torch.Tensor:
        with Image.open(mask_dir / case_id / f"s{seed}" / f"{region}.png") as image:
            return mask_image_to_token_mask(image, token_count=1024, token_grid=(32, 32))

    # 3. contrastive top-1 retrieval and feature cards
    retrieval_path = out / "retrieval.csv"
    done = set()
    if retrieval_path.exists():
        done = {(r["case_id"], int(r["edit"]) - 1) for r in records(pd.read_csv(retrieval_path))}
    edits = [
        (c["id"], k, e["region"], e["target"])
        for c in cases
        for k, e in enumerate(c["edits"])
        if (c["id"], k) not in done
    ]
    if edits:
        encoder = SiglipTextEncoder(model_id=SIGLIP, revision=SIGLIP_REVISION, device="cuda", local_files_only=False)
        queries = torch.stack([encoder(target) - encoder(region) for _, _, region, target in edits])
        index = load_file(str(DATA / "indexes/units" / BASE_UNIT / "index.safetensors"))
        found = retrieve(index, queries)
        found_rows = pd.DataFrame(
            [
                {
                    "case_id": cid,
                    "edit": k + 1,
                    "region": region,
                    "target": target,
                    "query": f"{target} - {region}",
                    "feature_id": int(found["feature_id"][i]),
                    "score": float(found["score"][i]),
                    "margin": float(found["margin"][i]),
                    "top10": " ".join(str(int(f)) for f in found["top10"][i]),
                }
                for i, (cid, k, region, target) in enumerate(edits)
            ]
        )
        if retrieval_path.exists():
            found_rows = pd.concat([pd.read_csv(retrieval_path), found_rows], ignore_index=True)
        found_rows.to_csv(retrieval_path, index=False)
        del encoder
        torch.cuda.empty_cache()
    retrieval = pd.read_csv(retrieval_path)
    features = {(r["case_id"], int(r["edit"])): int(r["feature_id"]) for r in records(retrieval)}
    card_dir = out / "cards"
    card_dir.mkdir(exist_ok=True)
    catalog = CATALOG / "units" / BASE_UNIT / "data/features"
    if catalog.is_dir():
        for fid in sorted(set(features.values())):
            if (card_dir / f"f{fid}.png").exists():
                continue
            table = pq.read_table(catalog / f"features-{fid // 256:05d}.parquet", columns=["feature_id", "card"])
            match = next(item for item in table.to_pylist() if int(item["feature_id"]) == fid)
            Image.open(io.BytesIO(match["card"]["bytes"])).convert("RGB").save(card_dir / f"f{fid}.png")

    if args.prepare_only:
        return

    # 4. every edit alone and every combination
    valid = {}
    for case, seed in pairs:
        valid[(case["id"], seed)] = all(
            int(token_mask(case["id"], seed, e["region"]).sum()) >= 2 for e in case["edits"]
        )
    jobs = [
        (case, seed, rhos)
        for case, seed in pairs
        if valid[(case["id"], seed)]
        for rhos in conditions(strengths)[1:]
        if not path(case["id"], seed, rhos).exists()
    ]
    for start in range(0, len(jobs), BATCH):
        chunk = jobs[start : start + BATCH]
        rows = padded(chunk)
        hooks = []
        for k in range(2):
            hooks.append(
                (
                    directions[[features[(c["id"], k + 1)] for c, _, _ in rows]],
                    torch.stack([token_mask(c["id"], s, c["edits"][k]["region"]) for c, s, _ in rows]),
                    torch.tensor([r[k] for _, _, r in rows], dtype=torch.float32),
                )
            )
        images = generate_composed_batch(
            adapter,
            environment,
            spec,
            prompts=[c["prompt"] for c, _, _ in rows],
            seeds=[s for _, s, _ in rows],
            edits=hooks,
            normalizer=bundle.normalizer,
            reference_l2=scales,
        )
        for (case, seed, rhos), image in zip(chunk, images, strict=False):
            image.save(path(case["id"], seed, rhos))
        print(f"generated {min(start + BATCH, len(jobs))}/{len(jobs)}", flush=True)
    del adapter
    torch.cuda.empty_cache()

    # 5. scoring
    import open_clip  # scoring-only dependency

    siglip = SiglipScorer(SIGLIP, revision=SIGLIP_REVISION, local_files_only=False)
    lpips = LpipsOutside()
    clip, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-L-14", pretrained="openai", force_quick_gelu=True, device="cuda", precision="bf16"
    )
    clip.train(False)
    tokenizer = open_clip.get_tokenizer("ViT-L-14")
    metrics = []
    for case, seed in pairs:
        if not valid[(case["id"], seed)]:
            metrics.append({"case_id": case["id"], "seed": seed, "valid": False})
            continue
        src = source(case["id"], seed)
        region_masks = [mask(case["id"], seed, e["region"]) for e in case["edits"]]
        boxes = [bbox_with_margin(m, 0.15) for m in region_masks]
        outside = ~dilate(np.logical_or(*region_masks), OUTSIDE_DILATION_PX)
        rhos_list = conditions(strengths)[1:]
        outputs = []
        for rhos in rhos_list:
            with Image.open(path(case["id"], seed, rhos)) as image:
                outputs.append(image.convert("RGB"))
        row_metrics = [
            {
                "case_id": case["id"],
                "kind": "one-region" if case["edits"][0]["region"] == case["edits"][1]["region"] else "two-regions",
                "seed": seed,
                "valid": True,
                "rho_1": rhos[0],
                "rho_2": rhos[1],
                "image": str(path(case["id"], seed, rhos).relative_to(out)),
            }
            for rhos in rhos_list
        ]
        for k, edit in enumerate(case["edits"]):
            texts = [edit["target"]] * len(outputs)
            deltas = batched_region_deltas(
                siglip, [src] * len(outputs), outputs, [boxes[k]] * len(outputs), texts, batch_size=64
            )
            crops = [im.crop(boxes[k]) for im in [src, *outputs]]
            with torch.inference_mode():
                feats = clip.encode_image(
                    torch.stack([preprocess(im) for im in crops]).cuda().to(torch.bfloat16), normalize=True
                ).float()
                text = clip.encode_text(tokenizer([edit["target"]]).cuda(), normalize=True).float()
                clip_delta = ((feats[1:] - feats[:1]) * text).sum(-1).cpu().tolist()
            for row, d, c in zip(row_metrics, deltas, clip_delta, strict=True):
                row[f"siglip_{k + 1}"] = float(d)
                row[f"clip_{k + 1}"] = float(c)
        preservation = lpips.outside_lpips_many([src] * len(outputs), outputs, [outside] * len(outputs), batch_size=16)
        for row, value in zip(row_metrics, preservation, strict=True):
            row["lpips_out"] = float(value)
        metrics.extend(row_metrics)
    frame = pd.DataFrame(metrics)
    write_table(out / "metrics.parquet", frame)
    chosen = select(frame[frame["valid"]])
    chosen.to_csv(out / "selected.csv", index=False)

    # 6. review sheets: source with masks, each edit alone at its selected strength, both together
    review = out / "review"
    review.mkdir(exist_ok=True)
    size = 256
    for case in cases:
        sheet = Image.new("RGB", (4 * size, len(seeds) * (size + 18)), "white")
        draw = ImageDraw.Draw(sheet)
        for i, seed in enumerate(seeds):
            pick = chosen[(chosen["case_id"] == case["id"]) & (chosen["seed"] == seed)]
            if pick.empty:
                continue
            p = pick.iloc[0]
            region_masks = [mask(case["id"], seed, e["region"]) for e in case["edits"]]
            tiles = [(0.0, 0.0), (p["rho_1"], 0.0), (0.0, p["rho_2"]), (p["rho_1"], p["rho_2"])]
            for j, rhos in enumerate(tiles):
                with Image.open(path(case["id"], seed, rhos)) as image:
                    sheet.paste(outline(image, region_masks if j == 0 else [], size), (j * size, i * (size + 18)))
            draw.text(
                (4, i * (size + 18) + size + 2),
                f"s{seed} rho {p['rho_1']:g}/{p['rho_2']:g} siglip {p['siglip_1']:+.3f}/{p['siglip_2']:+.3f} "
                f"clip {p['clip_1']:+.3f}/{p['clip_2']:+.3f} lpips {p['lpips_out']:.3f} "
                f"{'OK' if p['success'] else 'fail'}",
                fill="black",
            )
        sheet.save(review / f"{case['id']}.jpg", quality=90)
    # strength grids: edit 1 down the rows, edit 2 across the columns, the rule's choice framed in green
    grid_dir = review / "grids"
    grid_dir.mkdir(exist_ok=True)
    levels = [0.0, *strengths]
    thumb = 128
    for case, seed in pairs:
        if not valid[(case["id"], seed)]:
            continue
        pick = chosen[(chosen["case_id"] == case["id"]) & (chosen["seed"] == seed)].iloc[0]
        sheet = Image.new("RGB", (len(levels) * thumb, len(levels) * (thumb + 12)), "white")
        draw = ImageDraw.Draw(sheet)
        for i, r1 in enumerate(levels):
            for j, r2 in enumerate(levels):
                x, y = j * thumb, i * (thumb + 12)
                with Image.open(path(case["id"], seed, (r1, r2))) as image:
                    sheet.paste(image.convert("RGB").resize((thumb, thumb), Image.Resampling.LANCZOS), (x, y))
                draw.text((x + 2, y + thumb), f"{r1:g}/{r2:g}", fill="black")
                if np.isclose(r1, pick["rho_1"]) and np.isclose(r2, pick["rho_2"]):
                    draw.rectangle((x, y, x + thumb - 1, y + thumb - 1), outline=(0, 200, 0), width=4)
        sheet.save(grid_dir / f"{case['id']}_s{seed}.jpg", quality=88)
    summary = {
        "valid_case_seeds": int(sum(valid.values())),
        "successes": {
            kind: int(chosen[chosen["kind"] == kind]["success"].sum()) for kind in ("one-region", "two-regions")
        },
        "valid_by_kind": {kind: int((chosen["kind"] == kind).sum()) for kind in ("one-region", "two-regions")},
    }
    write_json(out / "summary.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
