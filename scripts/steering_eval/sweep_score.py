"""Generate-and-score runner for the calibration-test sweep, the outside-change (attention-mask) analysis and the
random-feature and feature-rank strength sweeps.

    python -m scripts.steering_eval.sweep_score --mode {sweep,attention,random,rank} --root RUN_ROOT --data DATA \
        --stage {prepare,work,merge} [options]

``sweep``: every case x seed, the five layer-14 SAEs x {direct, contrastive} x
the ten strengths (each SAE's frozen top-1 feature,
``data/top1_features.csv``), Oracle Dense x the ten strengths, and one score row
each for No intervention (``source.png``) and Oracle Prompt (``target.png``).

``attention``: mean-center TopK, direct and contrastive, at the global fixed
strength of the case's fold (``data/global_fixed_strengths.csv``), in three
arms: ``current`` (normal steering), ``mask`` (outside queries attend only to
outside tokens, ``masked_attention.py``) and ``mask_rho0`` (the same mask,
rho = 0).

``random``: the 200 retrieval-baseline cases (``data/random_features.csv``), mean-center TopK, the ten strengths
for direct and contrastive retrieval and for the case's random eligible feature (one uniform draw per case from
the 18,297-feature pool, fixed across seeds, as the retrieval-baseline run drew it).

``rank``: every case, mean-center TopK, the ten strengths for five selectors: the top-1 direct and contrastive
features, the random feature (the same draw, extended to every case) and the last-ranked direct and contrastive
features (``data/rank_features.csv``, written by ``derive_rank_features.py``).

Generation is the existing benchmark path: same source prompt, the
``manual_seed(seed)`` noise per row, the relative-L2 hook at
``transformer_blocks.14`` on both sampler calls with ``R(t)`` per call, the
32x32 source-mask token mask and fixed batches of 16 padded by repeating the
last row. SAE rows go through ``register_relative_l2_raw_direction_hook`` with
the decoder direction already mapped to raw space on the GPU (the same values
and tensor layout as ``build_batched_relative_l2_decoder_delta`` for the none /
mean_center / rms normalizers); Oracle Dense rows reuse the library capture and
masked means, in batches of their own. Every output is scored in memory
against the case-seed's ``source.png``; no full-resolution image is written.

Stages: ``prepare`` writes ``RUN_ROOT/tasks/<mode>.json`` (seed-major shards of
``--shard-cases`` cases); ``work`` claims shards through exclusive lock files
and writes ``RUN_ROOT/shards/<mode>/<shard>.parquet`` atomically (finished
shards are skipped; a crashed shard is reclaimed after ``--stale-seconds`` or
with ``--reclaim``); ``merge`` writes ``RUN_ROOT/results/<mode>.parquet``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import signal
import socket
import sys
import time
from collections.abc import Iterable, Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image

from dscope.bench.schema import BenchmarkCase, load_cases
from scripts.steering_eval.common import (
    BASE_UNIT,
    SIGLIP,
    SIGLIP_REVISION,
    SOURCE,
    UNITS,
    image_key,
    protocol,
    read_json,
    write_json,
    write_table,
)
from scripts.steering_eval.sweep_support import (
    ATTENTION_ARMS,
    CHANGE_THRESHOLD,
    REGION_NAMES,
    RETRIEVALS,
    STRENGTHS,
    fold_of,
    heartbeat,
    make_shards,
    next_claim,
    pending_shards,
    release,
    shard_output,
    spatial_regions,
)

DATA_DIR = Path(__file__).resolve().parent / "data"
ENVIRONMENT_ID = "sana_student_default"
LAYER = 14
TOKEN_GRID = (32, 32)
TOKENS = TOKEN_GRID[0] * TOKEN_GRID[1]
ENCODER_COLUMNS = ("region_delta", "clip_delta", "clip_h_delta", "dfn_delta")
PIXEL_COLUMNS = (
    "lpips_out",
    "mse_out",
    "psnr_out",
    "frac_changed_out",
    "lpips_out_tok",
    "mse_out_tok",
    "psnr_out_tok",
    "frac_changed_out_tok",
    "lpips_band_12_32",
    "lpips_band_32_64",
    "lpips_band_64_inf",
    "mse_band_12_32",
    "mse_band_32_64",
    "mse_band_64_inf",
)
METRIC_COLUMNS = ENCODER_COLUMNS + PIXEL_COLUMNS


def log(**event: Any) -> None:
    print(json.dumps({"time": time.strftime("%H:%M:%S"), **event}, default=str), flush=True)


# ----------------------------------------------------------------------------------------------- tables
def load_tables(
    data_dir: Path = DATA_DIR, mode: str | None = None
) -> tuple[pd.DataFrame, dict[tuple[str, str, str], int], dict[Any, float]]:
    """Case split (indexed by case_id, with fold), frozen features and global fixed strengths.

    ``rank`` mode also reads ``rank_features.csv``, whose random draws must agree with ``random_features.csv``.
    """
    split = pd.read_csv(data_dir / "calibration_test_split.csv")
    if not split["case_id"].is_unique or len(split) != 1000:
        raise ValueError("calibration_test_split.csv must list 1,000 unique cases")
    if (split.groupby("concept")["half"].nunique() != 1).any():
        raise ValueError("a concept spans both halves")
    split["fold"] = split["half"].map(fold_of).astype(int)
    tables = [pd.read_csv(data_dir / "top1_features.csv")]
    if (data_dir / "random_features.csv").exists():
        tables.append(pd.read_csv(data_dir / "random_features.csv"))
    if mode == "rank":
        tables.append(pd.read_csv(data_dir / "rank_features.csv"))
    features = pd.concat(tables, ignore_index=True)[["unit", "retrieval", "case_id", "feature_id"]]
    if (features.groupby(["unit", "retrieval", "case_id"])["feature_id"].nunique() > 1).any():
        raise ValueError("the feature tables disagree on a (unit, retrieval, case)")
    top1 = {
        (str(u), str(r), str(c)): int(f)
        for u, r, c, f in features[["unit", "retrieval", "case_id", "feature_id"]].itertuples(index=False)
    }
    strengths = pd.read_csv(data_dir / "global_fixed_strengths.csv")
    fixed = {
        (str(u), str(r), int(f)): float(rho)
        for u, r, f, rho in strengths[["unit", "retrieval", "fold", "rho"]].itertuples(index=False)
    }
    return split.set_index("case_id"), top1, fixed


def load_benchmark(data: Path) -> list[BenchmarkCase]:
    cases = load_cases(SOURCE / "benchmarks/fsgs/benchmark.jsonl")
    pod_copy = data / "benchmark/benchmark.jsonl"
    if pod_copy.exists() and [c.to_dict() for c in load_cases(pod_copy)] != [c.to_dict() for c in cases]:
        raise ValueError(f"{pod_copy} differs from the repository benchmark")
    return cases


RANDOM_RETRIEVALS = (*RETRIEVALS, "random")
RANK_RETRIEVALS = (*RANDOM_RETRIEVALS, "direct_last", "contrastive_last")


def mode_units(mode: str) -> list[str]:
    return list(UNITS) if mode == "sweep" else [BASE_UNIT]


def mode_retrievals(mode: str) -> tuple[str, ...]:
    return {"random": RANDOM_RETRIEVALS, "rank": RANK_RETRIEVALS}.get(mode, RETRIEVALS)


def row_image_key(row: dict[str, Any]) -> str:
    key = image_key({**row, "mask_id": "sam3"})
    return f"{key}__attn-{row['arm']}" if row["mode"] == "attention" else key


def plan_case(
    mode: str,
    case_id: str,
    meta: dict[str, Any],
    seed: int,
    top1: dict[tuple[str, str, str], int],
    fixed: dict[Any, float],
) -> list[dict[str, Any]]:
    """Every output row of one case-seed, in generation order (metrics are filled in later)."""
    base = {
        "mode": mode,
        "case_id": case_id,
        "concept": meta["concept"],
        "category": meta["category"],
        "regime": meta["regime"],
        "half": meta["half"],
        "fold": int(meta["fold"]),
        "seed": int(seed),
        "target_id": meta["concept"],
        "topic": meta["category"],
        "difficulty": meta["regime"],
        "attention_mask": False,
    }
    rows: list[dict[str, Any]] = []
    if mode == "sweep":
        for unit in UNITS:
            for retrieval in RETRIEVALS:
                feature = top1[(unit, retrieval, case_id)]
                for rho in STRENGTHS:
                    rows.append(
                        {
                            **base,
                            "arm": "steer",
                            "unit": unit,
                            "retrieval": retrieval,
                            "method": f"sae__{unit}__{retrieval}",
                            "feature_id": feature,
                            "rho": rho,
                        }
                    )
        for rho in STRENGTHS:
            rows.append(
                {**base, "arm": "dense", "unit": "dense", "retrieval": "shared", "method": "dense"}
                | {"feature_id": -1, "rho": rho}
            )
        for arm, unit in (("source", "no_intervention"), ("prompt", "prompt_rewrite")):
            rows.append(
                {**base, "arm": arm, "unit": unit, "retrieval": "shared", "method": unit, "feature_id": -1}
                | {"rho": float("nan")}
            )
    elif mode in ("random", "rank"):
        for retrieval in mode_retrievals(mode):
            feature = top1[(BASE_UNIT, retrieval, case_id)]
            for rho in STRENGTHS:
                rows.append(
                    {
                        **base,
                        "arm": "steer",
                        "unit": BASE_UNIT,
                        "retrieval": retrieval,
                        "method": f"sae__{BASE_UNIT}__{retrieval}",
                        "feature_id": feature,
                        "rho": rho,
                    }
                )
    elif mode == "attention":
        for retrieval in RETRIEVALS:
            feature = top1[(BASE_UNIT, retrieval, case_id)]
            rho = fixed[(BASE_UNIT, retrieval, int(meta["fold"]))]
            for arm in ATTENTION_ARMS:
                rows.append(
                    {
                        **base,
                        "arm": arm,
                        "unit": BASE_UNIT,
                        "retrieval": retrieval,
                        "method": f"sae__{BASE_UNIT}__{retrieval}",
                        "feature_id": feature,
                        "rho": 0.0 if arm == "mask_rho0" else rho,
                        "attention_mask": arm != "current",
                    }
                )
    else:
        raise ValueError(f"unknown mode {mode!r}")
    for row in rows:
        # image_key names the image (shared by direct and contrastive when they retrieve the same feature,
        # which is then generated once); row_key names the output row.
        row["image_key"] = row_image_key(row)
        row["row_key"] = f"{row['image_key']}|{row['retrieval']}"
    return rows


def rows_per_case(mode: str) -> int:
    if mode == "sweep":
        return len(STRENGTHS) * (2 * len(UNITS) + 1) + 2
    if mode in ("random", "rank"):
        return len(STRENGTHS) * len(mode_retrievals(mode))
    return 2 * len(ATTENTION_ARMS)


def chunk_stream(groups: Iterable[Sequence[dict[str, Any]]], size: int) -> Iterator[list[dict[str, Any]]]:
    """Fixed-size chunks over a lazily produced sequence of row groups (the last chunk may be short)."""
    pending: list[dict[str, Any]] = []
    for group in groups:
        pending.extend(group)
        while len(pending) >= size:
            yield pending[:size]
            pending = pending[size:]
    if pending:
        yield pending


# ----------------------------------------------------------------------------------------------- references
@dataclass
class Reference:
    """Reference images, masks and regions of one case-seed (loaded on a background thread)."""

    case: BenchmarkCase
    seed: int
    source: Image.Image
    tokens: torch.Tensor
    mask: np.ndarray[Any, Any]
    target: Image.Image | None = None
    target_tokens: torch.Tensor | None = None
    box: tuple[int, int, int, int] | None = None
    regions: dict[str, np.ndarray[Any, Any]] = field(default_factory=dict)

    @property
    def mask_tokens(self) -> int:
        return int(self.tokens.sum())

    @property
    def valid(self) -> bool:
        """>= 2 active mask tokens and a non-empty outside region."""
        return self.mask_tokens >= 2 and bool(self.regions.get("outside", np.zeros(1, dtype=bool)).any())


def reference_dir(data: Path, case_id: str, seed: int) -> Path:
    return data / f"references/seed-{seed}/references" / case_id / f"seed{seed}"


def load_reference(data: Path, case: BenchmarkCase, seed: int, *, need_target: bool) -> Reference:
    from dscope.bench.metrics.masks import bbox_with_margin
    from dscope.steering.masks import mask_image_to_token_mask

    directory = reference_dir(data, case.case_id, seed)
    with Image.open(directory / "source.png") as image:
        source = image.convert("RGB")
    if (directory / "mask_source.png").exists():
        with Image.open(directory / "mask_source.png") as image:
            tokens = mask_image_to_token_mask(image, token_count=TOKENS, token_grid=TOKEN_GRID)
            mask = np.asarray(image.convert("L")) >= 128
    else:
        tokens = torch.zeros(TOKENS, dtype=torch.bool)
        mask = np.zeros((source.height, source.width), dtype=bool)
    ref = Reference(case=case, seed=seed, source=source, tokens=tokens, mask=mask)
    if mask.any():
        ref.box = bbox_with_margin(mask, 0.15)
        ref.regions = spatial_regions(mask, tokens.numpy(), TOKEN_GRID)
    if need_target:
        if (directory / "target.png").exists():
            with Image.open(directory / "target.png") as image:
                ref.target = image.convert("RGB")
        ref.target_tokens = torch.zeros(TOKENS, dtype=torch.bool)
        if (directory / "mask_target.png").exists():
            with Image.open(directory / "mask_target.png") as image:
                ref.target_tokens = mask_image_to_token_mask(image, token_count=TOKENS, token_grid=TOKEN_GRID)
    return ref


# ----------------------------------------------------------------------------------------------- directions
def raw_decoder_rows(rows: torch.Tensor, normalizer: Any, device: torch.device | str) -> torch.Tensor:
    """SAE decoder rows in raw residual space, computed exactly as ``decoder_direction_in_raw_space``."""
    rows = rows.to(device=device, dtype=torch.float32)
    kind = normalizer.config.type
    if kind in {"none", "mean_center"}:
        return rows
    if kind in {"mean_scalar_norm", "mean_std", "rms"}:
        return rows * normalizer.scale.to(device=device, dtype=torch.float32)
    raise NotImplementedError(f"normalizer {kind!r} needs per-token raw directions")


# ----------------------------------------------------------------------------------------------- scoring
class Scorer:
    """SigLIP 2 / CLIP-L / CLIP-H / DFN region gains and LPIPS / MSE / PSNR / change fractions outside, in memory."""

    def __init__(self, device: str = "cuda", threads: int = 4) -> None:
        import open_clip  # scoring-only dependency

        from dscope.bench.metrics.preservation import LpipsOutside
        from dscope.bench.metrics.region_score import SiglipScorer

        self.device = device
        self.pool = ThreadPoolExecutor(max(2, threads))
        self.siglip = SiglipScorer(SIGLIP, revision=SIGLIP_REVISION, local_files_only=False)
        self.lpips = LpipsOutside()
        self.transforms: dict[str, Any] = {}
        self.clips: dict[str, tuple[Any, str, Any]] = {}
        for column, name, tag, quick in (
            ("clip_delta", "ViT-L-14", "openai", True),
            ("clip_h_delta", "ViT-H-14", "laion2b_s32b_b79k", False),
            ("dfn_delta", "ViT-H-14", "dfn5b", True),
        ):
            model, _, preprocess = open_clip.create_model_and_transforms(
                name, pretrained=tag, force_quick_gelu=quick, device=device, precision="bf16"
            )
            model.train(False)
            key = repr(preprocess)
            self.transforms.setdefault(key, preprocess)
            self.clips[column] = (model, key, open_clip.get_tokenizer(name))
        self.cases: dict[tuple[str, int], dict[str, Any]] = {}

    # -- encoders
    def _siglip_inputs(self, crops: Sequence[Image.Image]) -> Any:
        return self.siglip._processor(images=[crop.convert("RGB") for crop in crops], return_tensors="pt")

    def _siglip_images(self, inputs: Any) -> torch.Tensor:
        model = self.siglip._model
        inputs = inputs.to(self.device)
        if "pixel_attention_mask" in inputs:  # NaFlex SigLIP 2
            out = model.vision_model(
                pixel_values=inputs["pixel_values"],
                attention_mask=inputs["pixel_attention_mask"],
                spatial_shapes=inputs["spatial_shapes"],
            )
        else:
            out = model.vision_model(pixel_values=inputs["pixel_values"])
        embeds = out.pooler_output
        embeds = embeds / embeds.norm(p=2, dim=-1, keepdim=True)  # SiglipModel.forward
        return embeds / embeds.norm(dim=-1, keepdim=True)  # SiglipScorer.score_many

    def _siglip_text(self, text: str) -> torch.Tensor:
        inputs = self.siglip._processor(text=[text], return_tensors="pt", padding="max_length").to(self.device)
        keys = ("input_ids", "attention_mask", "position_ids")
        embeds = self.siglip._model.text_model(**{k: inputs[k] for k in keys if k in inputs}).pooler_output
        embeds = embeds / embeds.norm(p=2, dim=-1, keepdim=True)
        return embeds / embeds.norm(dim=-1, keepdim=True)

    def _image_scores(self, crops: Sequence[Image.Image], texts: dict[str, torch.Tensor]) -> dict[str, list[float]]:
        """Per-crop image-text scores; ``texts[column]`` is [len(crops), dim]."""
        siglip_inputs: Future[Any] = self.pool.submit(self._siglip_inputs, crops)
        tensors = {key: torch.stack(list(self.pool.map(t, crops))) for key, t in self.transforms.items()}
        scores: dict[str, list[float]] = {}
        with torch.inference_mode():
            for column, (model, key, _) in self.clips.items():
                features = model.encode_image(tensors[key].to(self.device).to(torch.bfloat16), normalize=True).float()
                scores[column] = (features * texts[column]).sum(-1).cpu().tolist()
            image = self._siglip_images(siglip_inputs.result())
            scores["region_delta"] = [float(v) for v in (image * texts["region_delta"]).sum(dim=-1).tolist()]
        return scores

    def prepare_case(self, ref: Reference) -> dict[str, Any]:
        """Text embeddings, source crop scores and GPU source/region tensors, once per case-seed."""
        key = (ref.case.case_id, ref.seed)
        if key in self.cases:
            return self.cases[key]
        assert ref.box is not None
        text = ref.case.target_concept
        with torch.inference_mode():
            texts = {
                column: model.encode_text(tokenizer([text]).to(self.device), normalize=True).float()
                for column, (model, _, tokenizer) in self.clips.items()
            }
            texts["region_delta"] = self._siglip_text(text)
        crop = ref.source.crop(ref.box)
        source_scores = {column: values[0] for column, values in self._image_scores([crop], texts).items()}
        crop.close()
        entry = {
            "texts": texts,
            "source_scores": source_scores,
            "source": torch.from_numpy(np.asarray(ref.source).copy()).to(self.device),
            "regions": {name: torch.from_numpy(ref.regions[name]).to(self.device) for name in REGION_NAMES},
        }
        self.cases[key] = entry
        return entry

    def forget(self) -> None:
        self.cases.clear()

    def _pixel_scores(self, entries: Sequence[dict[str, Any]], images: Sequence[Image.Image]) -> list[dict[str, float]]:
        out = torch.from_numpy(np.stack([np.asarray(image) for image in images])).to(self.device)
        src = torch.stack([entry["source"] for entry in entries])
        regions = {name: torch.stack([entry["regions"][name] for entry in entries]) for name in REGION_NAMES}
        with torch.inference_mode():
            # LpipsOutside._to_tensor: x / 255 * 2 - 1 in float32, then the spatial LPIPS map [n, 1, H, W].
            lpips_map = self.lpips._metric(
                (src.permute(0, 3, 1, 2).float() / 255.0) * 2.0 - 1.0,
                (out.permute(0, 3, 1, 2).float() / 255.0) * 2.0 - 1.0,
            )[:, 0]
            return pixel_metrics(src, out, regions, lpips_map)

    def score(self, refs: Sequence[Reference], images: Sequence[Image.Image]) -> list[dict[str, float]]:
        """Metrics of valid outputs (each paired with its case-seed reference)."""
        if not images:
            return []
        entries = [self.prepare_case(ref) for ref in refs]
        crops = [image.crop(ref.box) for ref, image in zip(refs, images, strict=True)]  # type: ignore[arg-type]
        texts = {column: torch.cat([entry["texts"][column] for entry in entries]) for column in ENCODER_COLUMNS}
        scores = self._image_scores(crops, texts)
        for crop in crops:
            crop.close()
        pixels = self._pixel_scores(entries, images)
        rows = []
        for i, entry in enumerate(entries):
            gains = {column: scores[column][i] - entry["source_scores"][column] for column in ENCODER_COLUMNS}
            rows.append({**gains, **pixels[i]})
        return rows


def pixel_metrics(
    src: torch.Tensor, out: torch.Tensor, regions: dict[str, torch.Tensor], lpips_map: torch.Tensor
) -> list[dict[str, float]]:
    """Region means of the LPIPS map, the per-pixel MSE and the changed-pixel indicator.

    ``src``/``out`` are uint8 [n, H, W, 3]; ``regions[name]`` bool [n, H, W]; ``lpips_map`` [n, H, W]. The MSE
    of a region is ``mean((src/255 - out/255)^2)`` over its pixels and channels (as ``image_worker``); a pixel
    is changed when its max-over-RGB absolute change exceeds 8/255. Empty regions give NaN.
    """
    error = ((src.float() / 255 - out.float() / 255) ** 2).double().sum(-1) / 3
    changed = ((src.to(torch.int16) - out.to(torch.int16)).abs().amax(-1) > CHANGE_THRESHOLD).double()
    dist = lpips_map.double()
    values: dict[str, list[float]] = {}
    for name in REGION_NAMES:
        weight = regions[name].double()
        count = weight.sum((-2, -1))
        values[f"lpips_{name}"] = ((dist * weight).sum((-2, -1)) / count).cpu().tolist()
        values[f"mse_{name}"] = ((error * weight).sum((-2, -1)) / count).cpu().tolist()
        values[f"changed_{name}"] = ((changed * weight).sum((-2, -1)) / count).cpu().tolist()
    bands = ("band_12_32", "band_32_64", "band_64_inf")
    rows = []
    for i in range(src.shape[0]):
        mse, mse_tok = values["mse_outside"][i], values["mse_outside_tok"][i]
        rows.append(
            {
                "lpips_out": values["lpips_outside"][i],
                "mse_out": mse,
                "psnr_out": psnr(mse),
                "frac_changed_out": values["changed_outside"][i],
                "lpips_out_tok": values["lpips_outside_tok"][i],
                "mse_out_tok": mse_tok,
                "psnr_out_tok": psnr(mse_tok),
                "frac_changed_out_tok": values["changed_outside_tok"][i],
                **{f"lpips_{band}": values[f"lpips_{band}"][i] for band in bands},
                **{f"mse_{band}": values[f"mse_{band}"][i] for band in bands},
            }
        )
    return rows


def psnr(mse: float) -> float:
    if not math.isfinite(mse):
        return float("nan")
    return float("inf") if mse == 0 else float(-10 * math.log10(mse))


# ----------------------------------------------------------------------------------------------- throughput
class Meter:
    def __init__(self, worker: str, every: int) -> None:
        self.worker = worker
        self.every = max(1, every)
        self.started = time.perf_counter()
        self.window_started = self.started
        self.images = self.window_images = self.batches = self.scored = 0

    def update(self, generated: int, scored: int, shard: str) -> None:
        self.images += generated
        self.window_images += generated
        self.scored += scored
        self.batches += 1
        if self.batches % self.every == 0:
            self.report(shard)

    def report(self, shard: str, final: bool = False) -> None:
        now = time.perf_counter()
        elapsed = now - self.started
        log(
            event="throughput_final" if final else "throughput",
            worker=self.worker,
            shard=shard,
            batches=self.batches,
            generated_images=self.images,
            scored_rows=self.scored,
            elapsed_s=round(elapsed, 1),
            images_per_s=round(self.images / max(elapsed, 1e-9), 3),
            recent_images_per_s=round(self.window_images / max(now - self.window_started, 1e-9), 3),
            peak_vram_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else None,
        )
        self.window_started, self.window_images = now, 0


# ----------------------------------------------------------------------------------------------- worker
class Runner:
    """One GPU worker: models, SAE directions and scorers loaded once; shards processed one at a time."""

    def __init__(self, args: argparse.Namespace, tasks: dict[str, Any]) -> None:
        from dscope.bench.environments import load_adapter
        from dscope.models.environment import resolve_environment
        from dscope.sae.checkpoint import load_checkpoint
        from dscope.steering.calibration import load_residual_rms

        self.args = args
        self.mode = args.mode
        self.root: Path = args.root
        self.data: Path = args.data
        self.split, self.top1, self.fixed = load_tables(mode=self.mode)
        self.cases = {case.case_id: case for case in load_benchmark(self.data)}
        self.environment = resolve_environment(
            protocol(), ENVIRONMENT_ID, device="cuda", cache_dir=None, local_files_only=False
        )
        if self.environment.uses_cfg:
            raise RuntimeError("the sweep assumes the CFG-free SANA-Sprint student")
        self.steps = int(self.environment.inference["num_inference_steps"])
        self.batch_size = int(args.batch_size or self.environment.fixed_batch_size)
        self.r_t = load_residual_rms(
            self.data / "calibration/residual-rms.json",
            environment=self.environment,
            layer=LAYER,
            hook_mode="block_output",
        )
        self.adapter = load_adapter(self.environment)
        self.spec = self.adapter.resolve_visual_hook(LAYER, "block_output")
        self.device = self.adapter.device
        case_ids = {cid for shard in tasks["shards"] for cid in shard["case_ids"]}
        self.directions: dict[tuple[str, int], torch.Tensor] = {}
        for unit in mode_units(self.mode):
            bundle = load_checkpoint(self.data / "sae/units" / unit / "best.pt")
            if bundle.metadata["unit_id"] != unit:
                raise ValueError(f"checkpoint unit {bundle.metadata['unit_id']} != {unit}")
            decoder = bundle.sae.decoder_directions().float().cpu()
            ids = sorted({self.top1[(unit, r, c)] for r in mode_retrievals(self.mode) for c in case_ids})
            raw = raw_decoder_rows(decoder[torch.tensor(ids)], bundle.normalizer, self.device)
            for i, feature in enumerate(ids):
                self.directions[(unit, feature)] = raw[i]
            del bundle, decoder
        self.controller = None
        if self.mode == "attention":
            from scripts.steering_eval.masked_attention import AttentionMaskController

            self.controller = AttentionMaskController(self.adapter.visual_transformer(), steered_block=LAYER)
        if args.vae_slicing:
            # Decode one image at a time: the batch-16 VAE decode is the memory peak (~42 GB), so slicing lets two
            # workers share a 96 GB GPU. Outputs are unchanged (each image is decoded independently either way).
            self.adapter.pipeline.vae.enable_slicing()
        if args.compile:
            compile_modules(self.adapter)
        self.scorer = Scorer(threads=args.loader_threads)
        self.loader = ThreadPoolExecutor(args.loader_threads)
        self.thumbs = ThreadPoolExecutor(2) if args.thumbnails else None
        self.meter = Meter(args.worker_id, args.log_every)

    # -- generation
    def generate(self, rows: list[dict[str, Any]], refs: dict[str, Reference], dense: dict[str, Any] | None) -> Any:
        """Images and relative-L2 summaries of ``rows`` (one fixed-shape batch, padded with the last row)."""
        from dscope.steering.generation import expand_cfg, run_hooked_generation
        from dscope.steering.strength import register_relative_l2_raw_direction_hook

        env = self.environment
        padded = rows + [rows[-1]] * (self.batch_size - len(rows))
        if dense is not None:
            # Oracle Dense: per-step CPU directions, as generate_dense_conditions passes them.
            directions = [torch.stack([dense[r["case_id"]][0][s] for r in padded]) for s in range(self.steps)]
        else:
            # SAE: one raw GPU direction per row for every step, as decoder_direction_in_raw_space yields it.
            shared = torch.stack([self.directions[(r["unit"], int(r["feature_id"]))] for r in padded])
            directions = [shared] * self.steps
        masks = torch.stack([refs[r["case_id"]].tokens for r in padded])
        rho = torch.tensor([float(r["rho"]) for r in padded], dtype=torch.float32)

        def factory(reports: Any) -> Any:
            handle = register_relative_l2_raw_direction_hook(
                self.adapter.visual_transformer(),
                self.spec,
                direction=[expand_cfg(d, env) for d in directions],
                token_masks=expand_cfg(masks, env),
                rho=expand_cfg(rho, env),
                reference_l2=self.r_t,
                scale_label="dense_raw" if dense is not None else "sae_raw",
                reports=reports,
            )
            return self.spec, handle

        if self.controller is not None:
            empty = torch.zeros(TOKENS, dtype=torch.bool)
            region = torch.stack([refs[r["case_id"]].tokens if r["attention_mask"] else empty for r in padded])
            self.controller.set_region(region.to(self.device))
        try:
            images, summaries = run_hooked_generation(
                self.adapter,
                env,
                prompts=[refs[r["case_id"]].case.source_prompt for r in padded],
                seeds=[int(r["seed"]) for r in padded],
                hook_factory=factory,
            )
        except BaseException:
            if self.controller is not None:
                self.controller.set_region(None)
            raise
        if self.controller is not None:
            self.controller.finish(self.steps)
        for image in images[len(rows) :]:
            image.close()
        for row, summary in zip(rows, summaries, strict=False):
            if float(row["rho"]) > 0 and float(summary["relative_l2_error_max"]) >= 0.02:
                raise RuntimeError(f"relative-L2 error {summary['relative_l2_error_max']} for {row['image_key']}")
        return images[: len(rows)], summaries[: len(rows)]

    def dense_directions(self, case_ids: list[str], seed: int, refs: dict[str, Reference]) -> dict[str, Any]:
        """Per-step Oracle Dense directions and activity, exactly as generate_dense_conditions computes them."""
        from dscope.bench.cases import case_seed_rows, fixed_batches
        from dscope.bench.generate import capture_block_activation_steps, masked_means

        out: dict[str, Any] = {}
        cases = [self.cases[cid] for cid in case_ids]
        for batch in fixed_batches(case_seed_rows(cases, [seed]), self.environment.fixed_batch_size):
            env, spec = self.environment, self.spec
            source_steps = capture_block_activation_steps(self.adapter, env, spec, batch, target=False)
            target_steps = capture_block_activation_steps(self.adapter, env, spec, batch, target=True)
            source_masks = torch.stack([refs[row.case.case_id].tokens for row in batch])
            target_masks = torch.stack([refs[row.case.case_id].target_tokens for row in batch])  # type: ignore[misc]
            active = (source_masks.sum(1) >= 2) & (target_masks.sum(1) >= 2)
            by_step = []
            for source, target in zip(source_steps, target_steps, strict=True):
                source_means, source_active = masked_means(source, source_masks)
                target_means, target_active = masked_means(target, target_masks)
                direction = target_means - source_means
                by_step.append(direction)
                active &= source_active & target_active
                active &= direction.square().sum(dim=1) > 0
            for i, row in enumerate(batch):
                if not row.padding:
                    out[row.case.case_id] = ([d[i].clone() for d in by_step], bool(active[i]))
            del source_steps, target_steps
        return out

    # -- one shard
    def run_shard(self, shard: dict[str, Any], lock: Path) -> pd.DataFrame:
        seed = int(shard["seed"])
        case_ids = list(shard["case_ids"])
        sweep = self.mode == "sweep"
        futures = {
            cid: self.loader.submit(load_reference, self.data, self.cases[cid], seed, need_target=sweep)
            for cid in case_ids
        }
        refs: dict[str, Reference] = {}
        plans: dict[str, list[dict[str, Any]]] = {}
        metrics: dict[str, dict[str, Any]] = {}  # by image_key
        queued: set[str] = set()
        check: dict[str, Any] | None = None

        def ref(cid: str) -> Reference:
            if cid not in refs:
                refs[cid] = futures[cid].result()
            return refs[cid]

        def generation_groups() -> Iterator[list[dict[str, Any]]]:
            nonlocal check
            for cid in case_ids:
                reference = ref(cid)
                rows = plan_case(self.mode, cid, self.split.loc[cid].to_dict(), seed, self.top1, self.fixed)
                plans[cid] = rows
                for row in rows:
                    row["mask_tokens"] = reference.mask_tokens
                    row["valid"] = reference.valid
                group = []
                for row in rows:
                    generated_here = row["valid"] and row["arm"] not in ("dense", "source", "prompt")
                    if generated_here and row["image_key"] not in queued:  # identical inputs: generate once
                        queued.add(row["image_key"])
                        group.append(row)
                if self.args.check_source and check is None and group:
                    check = {**group[0], "arm": "check_source", "rho": 0.0, "attention_mask": False}
                    check["image_key"] = check["image_key"] + "__check-source"
                    group = [check, *group]
                yield group

        def run(batch: list[dict[str, Any]], dense: dict[str, Any] | None) -> None:
            images, summaries = self.generate(batch, refs, dense)
            scored = []
            for row, image, summary in zip(batch, images, summaries, strict=True):
                if row["arm"] == "check_source":
                    record_check(row, image)
                    image.close()
                else:
                    scored.append((row, image, summary))
            results = self.scorer.score([refs[r["case_id"]] for r, _, _ in scored], [im for _, im, _ in scored])
            for (row, image, summary), result in zip(scored, results, strict=True):
                metrics[row["image_key"]] = {
                    **result,
                    "applied_rho": float(summary["applied_rho"]),
                    "relative_l2_error_max": float(summary["relative_l2_error_max"]),
                }
                self.finish_image(row, image)
            heartbeat(lock)
            self.meter.update(len(batch), len(scored), shard["name"])

        def record_check(row: dict[str, Any], image: Image.Image) -> None:
            source = np.asarray(refs[row["case_id"]].source).astype(np.int16)
            diff = int(np.abs(np.asarray(image).astype(np.int16) - source).max())
            result = {
                "shard": shard["name"],
                "mode": self.mode,
                "case_id": row["case_id"],
                "seed": seed,
                "unit": row["unit"],
                "feature_id": int(row["feature_id"]),
                "batch_size": self.batch_size,
                "compiled": bool(self.args.compile),
                "bit_exact": diff == 0,
                "max_abs_pixel_diff": diff,
            }
            write_json(self.root / "checks" / self.mode / f"{shard['name']}.json", result)
            log(event="check_source", **result)

        # Single-feature (and attention-arm) rows, streamed case by case while later references load.
        for batch in chunk_stream(generation_groups(), self.batch_size):
            run(batch, None)
        if sweep:
            valid = [cid for cid in case_ids if refs[cid].valid]
            dense = self.dense_directions(valid, seed, refs) if valid else {}
            heartbeat(lock)
            dense_rows = []
            for cid in case_ids:
                for row in plans[cid]:
                    if row["arm"] == "dense":
                        row["dense_active"] = bool(dense.get(cid, (None, False))[1])
                        row["valid"] = bool(row["valid"] and row["dense_active"])
                        if row["valid"]:
                            dense_rows.append(row)
            for start in range(0, len(dense_rows), self.batch_size):
                run(dense_rows[start : start + self.batch_size], dense)
            # Anchors: the cached source (No intervention) and target (Oracle Prompt) images.
            anchors = []
            for cid in case_ids:
                for row in plans[cid]:
                    if row["arm"] == "prompt" and refs[cid].target is None:
                        row["valid"] = False
                    if row["arm"] in ("source", "prompt") and row["valid"]:
                        anchors.append(row)
            for start in range(0, len(anchors), self.batch_size):
                part = anchors[start : start + self.batch_size]
                images = [
                    refs[r["case_id"]].source if r["arm"] == "source" else refs[r["case_id"]].target for r in part
                ]
                results = self.scorer.score([refs[r["case_id"]] for r in part], images)  # type: ignore[arg-type]
                for row, result in zip(part, results, strict=True):
                    metrics[row["image_key"]] = result
                heartbeat(lock)
                self.meter.update(0, len(part), shard["name"])
        rows = []
        for cid in case_ids:
            reference = refs[cid]
            for row in plans[cid]:
                values = metrics.get(row["image_key"], {})
                rows.append(
                    {
                        **row,
                        "dense_active": row.get("dense_active"),
                        "outside_px": int(reference.regions["outside"].sum()) if reference.regions else 0,
                        "outside_tok_px": int(reference.regions["outside_tok"].sum()) if reference.regions else 0,
                        **{column: float(values.get(column, np.nan)) for column in METRIC_COLUMNS},
                        "applied_rho": float(values.get("applied_rho", np.nan)),
                        "relative_l2_error_max": float(values.get("relative_l2_error_max", np.nan)),
                        "scored": bool(values),
                    }
                )
        frame = pd.DataFrame(rows)
        expected = len(case_ids) * rows_per_case(self.mode)
        if len(frame) != expected or not frame["row_key"].is_unique:
            raise RuntimeError(f"{shard['name']}: {len(frame)} rows, expected {expected} unique")
        if not (frame["valid"] == frame["scored"]).all():
            raise RuntimeError(f"{shard['name']}: a valid row was not scored")
        for reference in refs.values():
            reference.source.close()
            if reference.target is not None:
                reference.target.close()
        self.scorer.forget()
        return frame

    def finish_image(self, row: dict[str, Any], image: Image.Image) -> None:
        """Close a scored output, after saving its 256-px JPEG thumbnail when requested."""
        if self.thumbs is None:
            image.close()
            return
        unit = str(row["unit"]).removeprefix("sana_sprint_0.6b__layer_14__")
        name = f"{row['arm']}__{unit}__{row['retrieval']}__r{float(row['rho']):g}.jpg"
        path = self.root / "thumbs" / self.mode / row["case_id"] / f"s{row['seed']}" / name

        def save() -> None:
            path.parent.mkdir(parents=True, exist_ok=True)
            image.resize((256, 256), Image.Resampling.LANCZOS).save(path, quality=85)
            image.close()

        self.thumbs.submit(save)

    def loop(self, tasks: dict[str, Any]) -> None:
        shards = tasks["shards"]
        limit = len(shards) if self.args.max_shards is None else int(self.args.max_shards)
        done = 0
        shard_name = "-"
        stale = self.args.stale_seconds
        if self.args.reclaim:
            stale = min(stale, self.args.reclaim_seconds)
        try:
            while done < limit:
                claimed = next_claim(self.root, self.mode, shards, self.args.worker_id, stale_seconds=stale)
                if claimed is None:
                    break
                shard, lock = claimed
                shard_name = shard["name"]
                started = time.perf_counter()
                log(event="claim", worker=self.args.worker_id, shard=shard_name, cases=len(shard["case_ids"]))
                try:
                    frame = self.run_shard(shard, lock)
                    write_table(shard_output(self.root, self.mode, shard_name), frame)
                finally:
                    release(lock)
                done += 1
                log(
                    event="shard_done",
                    worker=self.args.worker_id,
                    shard=shard_name,
                    rows=len(frame),
                    valid=int(frame["valid"].sum()),
                    seconds=round(time.perf_counter() - started, 1),
                    remaining=len(pending_shards(self.root, self.mode, shards)),
                )
        finally:
            if self.thumbs is not None:
                self.thumbs.shutdown(wait=True)
            self.meter.report(shard_name, final=True)


def compile_modules(adapter: Any) -> None:
    """torch.compile each transformer block's forward (hooks stay eager) and the VAE decoder."""
    import torch._dynamo

    torch._dynamo.config.cache_size_limit = max(int(torch._dynamo.config.cache_size_limit), 128)
    transformer = adapter.visual_transformer()
    for block in transformer.transformer_blocks:
        block.forward = torch.compile(block.forward, dynamic=False)
    vae = adapter.pipeline.vae
    if vae is not None:
        vae.decoder.forward = torch.compile(vae.decoder.forward, dynamic=False)


# ----------------------------------------------------------------------------------------------- stages
def tasks_path(root: Path, mode: str) -> Path:
    return root / "tasks" / f"{mode}.json"


def build_tasks(args: argparse.Namespace) -> dict[str, Any]:
    split, top1, fixed = load_tables(mode=args.mode)
    cases = load_benchmark(args.data)
    if {case.case_id for case in cases} != set(split.index):
        raise ValueError("benchmark and calibration_test_split.csv list different cases")
    if args.mode == "random":  # only the cases with a drawn random feature, in benchmark order
        cases = [case for case in cases if (BASE_UNIT, "random", case.case_id) in top1]
        if not cases:
            raise ValueError("random mode needs data/random_features.csv")
    for case in cases:
        if case.target_id != split.loc[case.case_id, "concept"]:
            raise ValueError(f"{case.case_id}: target_id {case.target_id} != concept")
        for unit in mode_units(args.mode):
            for retrieval in mode_retrievals(args.mode):
                if (unit, retrieval, case.case_id) not in top1:
                    raise ValueError(f"no top-1 feature for {unit} {retrieval} {case.case_id}")
    if args.mode == "attention":
        for retrieval in RETRIEVALS:
            for fold in (0, 1):
                if (BASE_UNIT, retrieval, fold) not in fixed:
                    raise ValueError(f"no global fixed strength for {retrieval} fold {fold}")
    case_ids = [case.case_id for case in cases]
    if args.limit_cases is not None:
        case_ids = case_ids[: int(args.limit_cases)]
    return {
        "mode": args.mode,
        "seeds": args.seeds,
        "limit_cases": args.limit_cases,
        "shard_cases": args.shard_cases,
        "rows_per_case": rows_per_case(args.mode),
        "strengths": list(STRENGTHS),
        "units": mode_units(args.mode),
        "shards": make_shards(args.mode, case_ids, args.seeds, args.shard_cases),
    }


def prepare(args: argparse.Namespace) -> dict[str, Any]:
    tasks = build_tasks(args)
    path = tasks_path(args.root, args.mode)
    if path.exists():
        existing = read_json(path)
        if existing != tasks:
            raise RuntimeError(f"{path} exists with different settings; use a new --root")
        log(event="prepare", status="unchanged", shards=len(tasks["shards"]))
        return existing
    write_json(path, tasks)
    rows = sum(len(s["case_ids"]) for s in tasks["shards"]) * tasks["rows_per_case"]
    log(event="prepare", status="written", path=str(path), shards=len(tasks["shards"]), rows=rows)
    return tasks


def work(args: argparse.Namespace) -> None:
    path = tasks_path(args.root, args.mode)
    tasks = read_json(path) if path.exists() else prepare(args)
    if args.limit_cases is not None or args.seeds_given:
        wanted = build_tasks(args)
        if wanted != tasks:
            raise RuntimeError(f"--limit-cases/--seeds disagree with {path}; use a new --root")
    if not pending_shards(args.root, args.mode, tasks["shards"]):
        log(event="nothing_to_do", worker=args.worker_id)
        return
    runner = Runner(args, tasks)
    runner.loop(tasks)


def merge(args: argparse.Namespace) -> None:
    tasks = read_json(tasks_path(args.root, args.mode))
    paths = [shard_output(args.root, args.mode, shard["name"]) for shard in tasks["shards"]]
    missing = [path.stem for path in paths if not path.exists()]
    if missing and not args.allow_partial:
        raise RuntimeError(f"{len(missing)} shards unfinished, e.g. {missing[:5]}; --allow-partial merges anyway")
    frame = pd.concat([pd.read_parquet(path) for path in paths if path.exists()], ignore_index=True)
    if not frame["row_key"].is_unique:
        raise RuntimeError("duplicate row keys across shards")
    output = args.root / "results" / f"{args.mode}.parquet"
    write_table(output, frame)
    checks = [read_json(p) for p in sorted((args.root / "checks" / args.mode).glob("*.json"))]
    if checks:
        pd.DataFrame(checks).to_csv(args.root / "results" / f"{args.mode}_check_source.csv", index=False)
    summary = frame.groupby(["arm", "unit", "retrieval"], dropna=False)["valid"].agg(["size", "sum"])
    print(summary.to_string(), flush=True)
    log(
        event="merge",
        output=str(output),
        rows=len(frame),
        valid=int(frame["valid"].sum()),
        missing_shards=len(missing),
        check_source_bit_exact=f"{sum(c['bit_exact'] for c in checks)}/{len(checks)}",
        check_source_max_abs_diff=max((c["max_abs_pixel_diff"] for c in checks), default=None),
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--mode", choices=["sweep", "attention", "random", "rank"], required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--data", type=Path, default=Path(os.environ.get("DSCOPE_DATA_ROOT", "data/sana-layer14")))
    p.add_argument("--stage", choices=["prepare", "work", "merge"], required=True)
    p.add_argument("--seeds", type=str, default=None, help="comma-separated seeds (default 0,1,2)")
    p.add_argument("--limit-cases", type=int, default=None, help="first N benchmark cases (smoke tests)")
    p.add_argument("--shard-cases", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=None, help="generation batch (default: the environment's 16)")
    p.add_argument("--worker-id", default=None)
    p.add_argument("--stale-seconds", type=float, default=900.0)
    p.add_argument("--reclaim", action="store_true", help="treat claims idle for --reclaim-seconds as stale")
    p.add_argument("--reclaim-seconds", type=float, default=120.0)
    p.add_argument("--check-source", action="store_true", help="also generate rho=0 for the first case of a shard")
    p.add_argument("--thumbnails", action="store_true", help="save a 256-px JPEG per output")
    p.add_argument("--compile", action="store_true", help="torch.compile the transformer blocks and VAE decoder")
    p.add_argument("--vae-slicing", action="store_true", help="decode images one at a time to lower peak memory")
    p.add_argument("--log-every", type=int, default=20, help="log images/s every N batches")
    p.add_argument("--loader-threads", type=int, default=4)
    p.add_argument("--max-shards", type=int, default=None)
    p.add_argument("--allow-partial", action="store_true")
    args = p.parse_args(argv)
    args.seeds_given = args.seeds is not None
    args.seeds = [int(s) for s in (args.seeds or "0,1,2").split(",") if s.strip()]
    if args.worker_id is None:
        gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "all")
        args.worker_id = f"{socket.gethostname()}-gpu{gpu}-pid{os.getpid()}"
    return args


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))  # run the finally blocks that release claims
    {"prepare": prepare, "work": work, "merge": merge}[args.stage](args)


if __name__ == "__main__":
    main()
