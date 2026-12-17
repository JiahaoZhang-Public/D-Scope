"""Benchmark evaluation: Region SigLIP Delta and LPIPS-out (paper Sec. 4.3).

For a case-seed with source reference ``source.png`` and source region mask
``mask_source.png`` (SAM 3, ``dscope.bench.metrics.segmentation``):

- **Region SigLIP Delta** = SigLIP 2 score of the target concept on the
  bounding-box crop of the mask (``bbox_margin`` = 0.15 of the box size) of the
  steered image, minus the same score on the source image;
- **LPIPS-out** = spatial LPIPS (AlexNet) averaged outside the mask dilated by
  ``dilation_px`` = 12 pixels.

Two evaluators compute these metrics:

- :func:`evaluate_condition` scores one condition of a run directory from the
  PNG files (``dscope bench evaluate --lightweight``). A row is valid
  (``mask_valid``) when the source mask is non-empty. Rows are resumable:
  ``(case_id, seed)`` pairs already in the output file are skipped. The record
  keeps the full protocol's ``judge_id`` field (always ``null``).
- :class:`InMemoryScorer` scores images as they are generated, from the
  generation batch callbacks (``dscope bench generate --score``), and writes
  ``metrics/<condition>.jsonl``. This is the evaluator of the paper run: a row
  is valid only when the intervention was active (``active_mask`` of the
  generation metadata: at least two mask tokens, and for Oracle Dense also a
  valid target mask and a non-zero direction) *and* the source mask is
  non-empty. Its rows also carry the case strata, ``rho`` and the retrieved
  feature, and it scores each source crop once per case-seed.

The two validity rules differ for rows whose intervention was inactive; the
per-sample selection and seed summary (``dscope.bench.selection``,
``dscope.bench.summary``) read ``mask_valid`` from either record format.
"""

from __future__ import annotations

import json
import math
import os
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, TextIO, TypeVar

import numpy as np
from numpy.typing import NDArray

from dscope.bench.metrics.masks import bbox_with_margin, binarize, dilate, load_mask
from dscope.bench.metrics.region_score import RegionScorer, batched_region_deltas, region_delta
from dscope.bench.runs import MASK_SOURCE, SOURCE_IMG, TARGET_IMG, ref_dir, steered_path
from dscope.bench.schema import BenchmarkCase

__all__ = [
    "EvalConfig",
    "InMemoryScorer",
    "OutsideLpips",
    "evaluate_condition",
    "score_reference_anchor",
    "valid_metric_file",
]


class OutsideLpips(Protocol):
    """Outside-mask LPIPS (``dscope.bench.metrics.preservation.LpipsOutside`` or a test double)."""

    def outside_lpips(self, source_img: Any, steered_img: Any, outside_bool: NDArray[np.bool_]) -> float:
        """LPIPS outside the mask for one pair."""

    def outside_lpips_many(
        self,
        source_images: Sequence[Any],
        steered_images: Sequence[Any],
        outside_masks: Sequence[NDArray[np.bool_]],
        *,
        batch_size: int,
    ) -> list[float]:
        """LPIPS outside the mask for aligned pairs in batches."""


@dataclass
class EvalConfig:
    """Evaluation constants (``configs/paper/steering_benchmark/evaluation.yaml``).

    The paper's two metrics use ``dilation_px`` and ``bbox_margin``; the other
    fields belong to the full protocol's object-persistence and patch rules.
    """

    dilation_px: int = 12
    bbox_margin: float = 0.15
    min_area_frac: float = 0.005
    iou_threshold: float = 0.5
    max_patch_cover: float = 0.5

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> EvalConfig:
        """Build from a mapping, ignoring keys that are not fields."""
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**known)


def _load_done(path: Path) -> set[tuple[str, int]]:
    done: set[tuple[str, int]] = set()
    if path.exists():
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    done.add((row["case_id"], row["seed"]))
    return done


T = TypeVar("T")


def _chunks(values: Sequence[T], size: int) -> list[Sequence[T]]:
    if size <= 0:
        raise ValueError("batch size must be positive")
    return [values[start : start + size] for start in range(0, len(values), size)]


def _set_error(item: dict[str, Any], exc: Exception) -> None:
    item["row"]["error"] = f"{type(exc).__name__}: {exc}"


def _apply_region_siglip(items: list[dict[str, Any]], scorer: RegionScorer, batch_size: int) -> None:
    try:
        values = batched_region_deltas(
            scorer,
            [item["source"] for item in items],
            [item["steered"] for item in items],
            [item["bbox"] for item in items],
            [item["case"].target_concept for item in items],
            batch_size=batch_size,
        )
        for item, value in zip(items, values, strict=True):
            item["row"]["region_delta"] = value
    except Exception:
        for item in items:
            try:
                item["row"]["region_delta"] = region_delta(
                    scorer,
                    item["source"],
                    item["steered"],
                    item["bbox"],
                    item["case"].target_concept,
                )
            except Exception as exc:
                _set_error(item, exc)


def _apply_lpips(items: list[dict[str, Any]], metric: OutsideLpips, batch_size: int) -> None:
    try:
        values = metric.outside_lpips_many(
            [item["source"] for item in items],
            [item["steered"] for item in items],
            [item["outside"] for item in items],
            batch_size=batch_size,
        )
        for item, value in zip(items, values, strict=True):
            item["row"]["lpips_out"] = value
    except Exception:
        for item in items:
            try:
                item["row"]["lpips_out"] = metric.outside_lpips(
                    item["source"],
                    item["steered"],
                    item["outside"],
                )
            except Exception as exc:
                _set_error(item, exc)


def evaluate_condition(
    cases: list[BenchmarkCase],
    root: str | Path,
    condition: str,
    cfg: EvalConfig,
    out_path: str | Path,
    seeds: list[int],
    *,
    siglip: RegionScorer | None,
    lpips_outside: OutsideLpips | None,
    progress: bool = True,
    row_batch_size: int = 1,
    siglip_batch_size: int = 1,
    lpips_batch_size: int = 1,
) -> int:
    """Evaluate one condition of a run directory into ``out_path``; returns the number of newly written rows."""
    from PIL import Image

    if siglip is None or lpips_outside is None:
        raise ValueError("lightweight evaluation requires SigLIP and LPIPS")

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = _load_done(out_path)

    pending = [(case, seed) for case in cases for seed in seeds if (case.case_id, seed) not in done]
    progress_bar: Any = None
    if progress:
        from tqdm import tqdm

        progress_bar = tqdm(total=len(pending), desc=f"eval:{condition}", unit="case-seed")

    written = 0
    with open(out_path, "a", encoding="utf-8") as out:
        for chunk in _chunks(pending, row_batch_size):
            items: list[dict[str, Any]] = []
            for case, seed in chunk:
                row: dict[str, Any] = {
                    "condition": condition,
                    "case_id": case.case_id,
                    "seed": seed,
                    "judge_id": None,
                    "error": None,
                }
                item: dict[str, Any] = {"case": case, "seed": seed, "row": row}
                src_p = ref_dir(root, case.case_id, seed) / SOURCE_IMG
                mask_p = ref_dir(root, case.case_id, seed) / MASK_SOURCE
                ste_p = steered_path(root, condition, case.case_id, seed)
                item["steered_path"] = ste_p
                if not (src_p.exists() and mask_p.exists() and ste_p.exists()):
                    row["error"] = "missing input files"
                    items.append(item)
                    continue
                try:
                    item["source"] = Image.open(src_p).convert("RGB")
                    item["steered"] = Image.open(ste_p).convert("RGB")
                    item["mask"] = binarize(load_mask(mask_p, size=item["source"].size))
                    row["mask_valid"] = bool(item["mask"].any())
                    if row["mask_valid"]:
                        item["dilated"] = dilate(item["mask"], cfg.dilation_px)
                        item["outside"] = ~item["dilated"]
                except Exception as exc:
                    _set_error(item, exc)
                items.append(item)

            loaded = [item for item in items if "source" in item and not item["row"].get("error")]
            regional = [item for item in loaded if item["row"].get("mask_valid")]
            for item in regional:
                try:
                    item["bbox"] = bbox_with_margin(item["mask"], cfg.bbox_margin)
                except Exception as exc:
                    _set_error(item, exc)
            active = [item for item in regional if not item["row"].get("error")]
            if active:
                _apply_region_siglip(active, siglip, siglip_batch_size)
            active = [item for item in active if not item["row"].get("error")]
            if active:
                _apply_lpips(active, lpips_outside, lpips_batch_size)
            for item in items:
                out.write(json.dumps(item["row"], ensure_ascii=False) + "\n")
                for key in ("source", "steered"):
                    image = item.get(key)
                    if image is not None:
                        image.close()
            out.flush()
            written += len(items)
            if progress_bar is not None:
                progress_bar.update(len(items))
    if progress_bar is not None:
        progress_bar.close()
    return written


def valid_metric_file(path: Path, expected: int) -> bool:
    """Whether ``path`` holds exactly ``expected`` distinct ``(case_id, seed)`` rows, none with an error."""
    if not path.is_file():
        return False
    try:
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    except (OSError, json.JSONDecodeError):
        return False
    keys = {(row.get("case_id"), row.get("seed")) for row in rows}
    return len(rows) == expected and len(keys) == expected and all(row.get("error") is None for row in rows)


class InMemoryScorer:
    """Score generated images in memory with the paper run's validity rule; one JSONL file per condition.

    Pass :meth:`score_batch`, :meth:`finish_condition` and :meth:`is_complete`
    to the generation functions as ``batch_callback``, ``condition_callback``
    and ``skip_condition``. Rows are buffered and scored ``score_buffer_size``
    at a time; a condition is written to ``metrics/<condition>.partial`` and
    renamed to ``metrics/<condition>.jsonl`` once all ``len(cases) * len(seeds)``
    rows are scored. The SigLIP 2 and LPIPS models are loaded on the first
    scored condition.
    """

    def __init__(
        self,
        *,
        cases: Sequence[BenchmarkCase],
        seeds: Sequence[int],
        references: str | Path,
        output: str | Path,
        load_siglip: Callable[[], RegionScorer],
        load_lpips: Callable[[], OutsideLpips],
        config: EvalConfig | None = None,
        score_buffer_size: int = 64,
        siglip_batch_size: int = 64,
        lpips_batch_size: int = 16,
    ) -> None:
        if score_buffer_size <= 0 or siglip_batch_size <= 0 or lpips_batch_size <= 0:
            raise ValueError("score buffer and batch sizes must be positive")
        self.cases = {case.case_id: case for case in cases}
        self.seeds = [int(seed) for seed in seeds]
        self.references = Path(references)
        self.output = Path(output)
        self.config = config or EvalConfig()
        self.score_buffer_size = score_buffer_size
        self.siglip_batch_size = siglip_batch_size
        self.lpips_batch_size = lpips_batch_size
        self._load_siglip = load_siglip
        self._load_lpips = load_lpips
        self.source_scores: dict[tuple[str, int], float] = {}
        self.reference_cache: dict[tuple[str, int], dict[str, Any]] = {}
        self.siglip: RegionScorer | None = None
        self.lpips: OutsideLpips | None = None
        self.handles: dict[str, TextIO] = {}
        self.buffers: dict[str, list[tuple[dict[str, Any], Any]]] = {}
        self.condition_rows: dict[str, int] = {}
        self.condition_started: dict[str, float] = {}
        self.condition_timings: dict[str, float] = {}

    @property
    def expected_rows(self) -> int:
        """Rows of one complete condition: every case at every seed."""
        return len(self.cases) * len(self.seeds)

    def _load_models(self) -> None:
        if self.siglip is not None:
            return
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self.siglip = self._load_siglip()
        self.lpips = self._load_lpips()

    def metric_path(self, condition: str) -> Path:
        """``<output>/metrics/<condition>.jsonl``."""
        return self.output / "metrics" / f"{condition}.jsonl"

    def is_complete(self, condition: str) -> bool:
        """Whether the condition's metric file is complete (a ``skip_condition``)."""
        return valid_metric_file(self.metric_path(condition), self.expected_rows)

    def _start_condition(self, condition: str) -> None:
        if condition in self.handles:
            return
        self._load_models()
        self.condition_rows[condition] = 0
        self.condition_started[condition] = time.perf_counter()
        self.buffers[condition] = []
        partial = self.metric_path(condition).with_suffix(".partial")
        partial.parent.mkdir(parents=True, exist_ok=True)
        partial.unlink(missing_ok=True)
        self.handles[condition] = partial.open("w", encoding="utf-8")

    def _reference(self, case_id: str, seed: int) -> dict[str, Any]:
        from PIL import Image

        key = (case_id, seed)
        cached = self.reference_cache.get(key)
        if cached is not None:
            return cached
        directory = ref_dir(self.references, case_id, seed)
        with Image.open(directory / SOURCE_IMG) as image:
            source = image.convert("RGB")
        mask = binarize(load_mask(directory / MASK_SOURCE, size=source.size))
        cached = {"source": source, "mask": mask}
        if mask.any():
            box = bbox_with_margin(mask, self.config.bbox_margin)
            cached.update(
                {
                    "source_crop": source.crop(box),
                    "outside": ~dilate(mask, self.config.dilation_px),
                    "box": box,
                }
            )
        self.reference_cache[key] = cached
        return cached

    def score_batch(self, condition: str, metadata_rows: Sequence[Mapping[str, Any]], images: Sequence[Any]) -> None:
        """Buffer one generated batch (copies of the images) and score full buffers (a ``batch_callback``)."""
        if condition not in self.handles:
            self._start_condition(condition)
        for metadata, image in zip(metadata_rows, images, strict=True):
            self.buffers[condition].append((dict(metadata), image.copy()))
        while len(self.buffers[condition]) >= self.score_buffer_size:
            chunk = self.buffers[condition][: self.score_buffer_size]
            del self.buffers[condition][: self.score_buffer_size]
            self._score_records(condition, chunk)

    def _score_records(self, condition: str, records: list[tuple[dict[str, Any], Any]]) -> None:
        assert self.siglip is not None and self.lpips is not None
        handle = self.handles[condition]

        active_items: list[dict[str, Any]] = []
        output_rows: list[dict[str, Any]] = []
        for metadata, steered in records:
            case_id = str(metadata["case_id"])
            seed = int(metadata["seed"])
            case = self.cases[case_id]
            row: dict[str, Any] = {
                "condition": condition,
                "case_id": case_id,
                "seed": seed,
                "topic": case.topic,
                "difficulty": case.difficulty,
                "target_id": case.target_id,
                "target_concept": case.target_concept,
                "rho": float(metadata["rho"]),
                "active_mask": bool(metadata["active_mask"]),
                "mask_valid": bool(metadata["active_mask"]),
                "region_delta": None,
                "lpips_out": None,
                "error": None,
            }
            if metadata.get("feature_id") is not None:
                row.update(
                    {
                        "feature_id": int(metadata["feature_id"]),
                        "retrieval_strategy": str(metadata["retrieval_strategy"]),
                        "retrieval_score": float(metadata["retrieval_score"]),
                    }
                )
            output_rows.append(row)
            if not row["active_mask"]:
                continue
            reference = self._reference(case_id, seed)
            source = reference["source"]
            mask = reference["mask"]
            if not mask.any():
                row["active_mask"] = False
                row["mask_valid"] = False
                continue
            active_items.append(
                {
                    "key": (case_id, seed),
                    "case": case,
                    "row": row,
                    "source": source,
                    "steered": steered,
                    "source_crop": reference["source_crop"],
                    "steered_crop": steered.crop(reference["box"]),
                    "outside": reference["outside"],
                }
            )

        requests: list[Any] = []
        texts: list[str] = []
        slots: list[tuple[str, dict[str, Any]]] = []
        for item in active_items:
            if item["key"] not in self.source_scores:
                requests.append(item["source_crop"])
                texts.append(item["case"].target_concept)
                slots.append(("source", item))
            requests.append(item["steered_crop"])
            texts.append(item["case"].target_concept)
            slots.append(("steered", item))
        scores = self.siglip.score_many(requests, texts, batch_size=self.siglip_batch_size) if requests else []
        steered_scores: dict[tuple[str, int], float] = {}
        for score, (kind, item) in zip(scores, slots, strict=True):
            if kind == "source":
                self.source_scores[item["key"]] = score
            else:
                steered_scores[item["key"]] = score

        lpips_values = self.lpips.outside_lpips_many(
            [item["source"] for item in active_items],
            [item["steered"] for item in active_items],
            [item["outside"] for item in active_items],
            batch_size=self.lpips_batch_size,
        )
        for item, lpips_value in zip(active_items, lpips_values, strict=True):
            delta = steered_scores[item["key"]] - self.source_scores[item["key"]]
            if not (math.isfinite(delta) and math.isfinite(lpips_value)):
                raise RuntimeError(f"non-finite lightweight metric for {item['key']}")
            item["row"]["region_delta"] = delta
            item["row"]["lpips_out"] = lpips_value

        for row in output_rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
        handle.flush()
        self.condition_rows[condition] += len(output_rows)
        for item in active_items:
            item["steered_crop"].close()
        for _, image in records:
            image.close()

    def finish_condition(self, condition: str) -> None:
        """Score the remaining buffer and publish the condition's metric file (a ``condition_callback``)."""
        if condition not in self.handles:
            raise RuntimeError("cannot finalize an inactive condition")
        if self.buffers[condition]:
            self._score_records(condition, self.buffers[condition])
            self.buffers[condition] = []
        self.handles.pop(condition).close()
        expected = self.expected_rows
        rows = self.condition_rows.pop(condition)
        if rows != expected:
            raise RuntimeError(f"condition {condition} has {rows}/{expected} rows")
        partial = self.metric_path(condition).with_suffix(".partial")
        final = self.metric_path(condition)
        os.replace(partial, final)
        if not valid_metric_file(final, expected):
            raise RuntimeError(f"invalid completed metric file: {condition}")
        self.condition_timings[condition] = time.perf_counter() - self.condition_started.pop(condition)
        self.buffers.pop(condition)

    def close(self) -> None:
        """Release the cached references; every started condition must be finished."""
        if self.handles:
            raise RuntimeError(f"unfinished conditions: {sorted(self.handles)}")
        for reference in self.reference_cache.values():
            reference["source"].close()
            crop = reference.get("source_crop")
            if crop is not None:
                crop.close()
        self.reference_cache.clear()


def score_reference_anchor(scorer: InMemoryScorer, condition: str, *, image_name: str) -> int:
    """Score a reference image as an anchor condition (``rho`` 0, always active); returns the rows scored.

    ``no_intervention`` reuses ``source.png`` and ``prompt_rewrite`` (Oracle
    Prompt) ``target.png``. A complete metric file is kept.
    """
    from PIL import Image

    if image_name not in (SOURCE_IMG, TARGET_IMG):
        raise ValueError(f"anchor image must be {SOURCE_IMG} or {TARGET_IMG}")
    if scorer.is_complete(condition):
        return 0
    rows: list[dict[str, Any]] = [
        {"case_id": case_id, "seed": seed, "rho": 0.0, "active_mask": True}
        for case_id in scorer.cases
        for seed in scorer.seeds
    ]
    for start in range(0, len(rows), scorer.score_buffer_size):
        chunk = rows[start : start + scorer.score_buffer_size]
        images: list[Any] = []
        for row in chunk:
            with Image.open(ref_dir(scorer.references, str(row["case_id"]), int(row["seed"])) / image_name) as image:
                images.append(image.convert("RGB"))
        try:
            scorer.score_batch(condition, chunk, images)
        finally:
            for image in images:
                image.close()
    scorer.finish_condition(condition)
    return len(rows)
