"""Golden equivalence of ``dscope.bench`` with the legacy benchmark implementation (group ``bench/``).

Every case in ``golden.ids("bench/")`` has a runner below that feeds the case
inputs to the ported code the way the generator fed them to the legacy code
and compares with ``golden.check``. The model stand-ins (``FakeRegionScorer``,
``FakeSpatialLpips``) and the synthetic images are the generator's fakes,
re-implemented verbatim from their specification.

Values derived from float32 CPU kernels (the fake spatial LPIPS map, masked
activation means) are compared within the float32 tolerance their manifest
spec sets; the Oracle Dense direction digests (sha256 of float32 bytes) are
``informational`` there, and the test checks that the recorded digests are
the digests of the recorded directions instead. Regenerating this group with
the legacy code on the test machine and comparing in exact mode matches all
nine cases bitwise.
"""

from __future__ import annotations

import hashlib
import io
import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import yaml
from golden_support import GoldenCase, GoldenStore, sha256
from PIL import Image
from torch import Tensor, nn
from torch.nn import functional

from dscope.bench.build import build, spec_errors
from dscope.bench.cases import CaseSeed, case_seed_rows, cases_for_phase, fixed_batches
from dscope.bench.data import benchmark_path, load_benchmark, specs_dir, splits_path
from dscope.bench.evaluate import EvalConfig, evaluate_condition
from dscope.bench.generate import (
    condition_token,
    dense_condition_name,
    direction_digest,
    expand_cfg,
    load_token_masks,
    masked_means,
    sae_condition_name,
)
from dscope.bench.metrics import masks as m
from dscope.bench.metrics.preservation import LpipsOutside, object_persistence
from dscope.bench.metrics.region_score import (
    batched_region_and_leakage_deltas,
    batched_region_deltas,
    gray_out,
    leakage_delta,
    region_delta,
)
from dscope.bench.metrics.segmentation import combine_instance_masks, save_mask
from dscope.bench.runs import steered_mask_path, steered_path
from dscope.bench.schema import BenchmarkCase, case_errors, load_cases, validate_dataset
from dscope.bench.selection import (
    condition_parameters,
    method_group,
    select_lightweight_operating_point,
    select_lightweight_per_sample,
    select_per_sample_by_group,
)
from dscope.bench.summary import (
    aggregate_lightweight,
    common_population,
    is_valid_row,
    method_fields,
    per_seed_metrics,
    percent_of_reference,
    summarize_over_seeds,
)
from dscope.cli import main
from dscope.models.environment import ModelEnvironment, load_yaml_mapping, resolve_environment
from dscope.steering.calibration import conditional_rows, seeded_generators

ROOT = Path(__file__).resolve().parents[2]
STEERING_CONFIGS = ROOT / "configs" / "paper" / "steering_benchmark"
CASE_IDS = GoldenStore(Path(__file__).resolve().parent / "fixtures").ids("bench/")
UNIT = "sana_sprint_0.6b__layer_14__mean_center_mean__topk"
UNIT_B = "sana_sprint_0.6b__layer_14__rms__jumprelu"

Runner = Callable[[GoldenStore, GoldenCase, Path], None]


# ---------------------------------------------------------------------------
# The generator's fakes (golden README, "Fakes").
# ---------------------------------------------------------------------------


def _text_code(text: str) -> float:
    """Deterministic scalar in [0, 1) from the first 8 bytes of sha256(text)."""
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / float(1 << 64)


class FakeRegionScorer:
    """score(image, text) = (mean R - mean B) / 255 + 0.1 * text_code(text), in float64."""

    def score(self, image: Any, text: str) -> float:
        return self.score_many([image], [text], batch_size=1)[0]

    def score_many(self, images: Sequence[Any], texts: Sequence[str], *, batch_size: int) -> list[float]:
        if len(images) != len(texts):
            raise ValueError("images and texts must have the same length")
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        scores = []
        for image, text in zip(images, texts, strict=True):
            array = np.asarray(image.convert("RGB"), dtype=np.float64)
            scores.append(float((array[..., 0].mean() - array[..., 2].mean()) / 255.0 + 0.1 * _text_code(text)))
        return scores


class FakeSpatialLpips(nn.Module):
    """``avg_pool2d(mean_c |a - b|, 2)`` on [-1, 1] images -> ``[B, 1, H/2, W/2]``."""

    def forward(self, a: Tensor, b: Tensor) -> Tensor:
        return functional.avg_pool2d((a - b).abs().mean(dim=1, keepdim=True), kernel_size=2)


def fake_lpips_outside() -> LpipsOutside:
    """An ``LpipsOutside`` whose network is :class:`FakeSpatialLpips` (constructed without loading LPIPS)."""
    metric = object.__new__(LpipsOutside)
    metric._device = "cpu"
    metric._metric = FakeSpatialLpips()
    return metric


def synthetic_rgb(height: int, width: int, *, seed: int) -> Image.Image:
    """Smooth-plus-noise uint8 RGB image from ``numpy.random.default_rng(seed)``."""
    rng = np.random.default_rng(seed)
    yy, xx = np.meshgrid(np.linspace(0, 1, height), np.linspace(0, 1, width), indexing="ij")
    base = np.stack([xx, yy, 1.0 - xx * yy], axis=-1) * 180.0
    noise = rng.integers(0, 60, size=(height, width, 3))
    return Image.fromarray(np.clip(base + noise, 0, 255).astype(np.uint8))


def png_bytes(image: Image.Image) -> bytes:
    """Lossless PNG encoding (compress_level 0) of a PIL image."""
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", compress_level=0)
    return buffer.getvalue()


# ---------------------------------------------------------------------------
# Runners.
# ---------------------------------------------------------------------------


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _build(golden: GoldenStore, case: GoldenCase, tmp_path: Path) -> None:
    out = tmp_path / "bench_build"
    cases, splits = build(specs_dir(), out)
    reloaded = load_cases(out / "benchmark.jsonl")
    counts: dict[str, int] = {}
    for record in cases:
        for key in (record.topic, record.difficulty, record.split, f"{record.split}/{record.difficulty}"):
            counts[key] = counts.get(key, 0) + 1
    bad = BenchmarkCase.from_dict(
        {
            **cases[0].to_dict(),
            "topic": "weather",
            "vqa_target_question": "no mark",
            "source_conflict_concept": "x",
            "target_prompt": cases[0].source_prompt,
        }
    )
    spec = yaml.safe_load((specs_dir() / "color.yaml").read_text(encoding="utf-8"))
    golden.check(
        case,
        {
            "benchmark_sha256": sha256(out / "benchmark.jsonl"),
            "splits_sha256": sha256(out / "splits.json"),
            "committed_benchmark_sha256": sha256(benchmark_path()),
            "committed_splits_sha256": sha256(splits_path()),
            "row_count": len(cases),
            "reloaded_equal": [c.to_dict() for c in reloaded] == [c.to_dict() for c in cases],
            "counts": counts,
            "splits": splits,
            "first_case": cases[0].to_dict(),
            "last_case": cases[-1].to_dict(),
            "validate_dataset_errors": validate_dataset(cases),
            "case_errors_bad": case_errors(bad),
            "spec_errors_color_as_texture": spec_errors(spec, "texture")[:5],
        },
    )


def _phases_seeds_batches(golden: GoldenStore, case: GoldenCase, tmp_path: Path) -> None:
    del tmp_path
    cases = load_benchmark()
    phases: dict[str, Any] = {}
    for frontier in (2, 0):
        for phase in ("development", "frontier", "test", "all"):
            selected = cases_for_phase(cases, phase, frontier_contexts_per_target=frontier)  # type: ignore[arg-type]
            ids = [record.case_id for record in selected]
            phases[f"{phase}@frontier{frontier}"] = {
                "count": len(ids),
                "ids_sha256": _sha256_bytes(json.dumps(ids).encode()),
                "ids": ids if phase in ("development", "frontier") else ids[:10],
            }
    rows = case_seed_rows(cases[:50], [0, 1, 2])
    batches = []
    for batch_index, batch in enumerate(fixed_batches(rows, 16)):
        for position, row in enumerate(batch):
            batches.append(
                {
                    "batch": batch_index,
                    "position": position,
                    "case_id": row.case.case_id,
                    "seed": row.seed,
                    "padding": row.padding,
                }
            )
    noise = {
        str(seed): torch.randn(8, generator=seeded_generators(torch.device("cpu"), [seed])[0]).tolist()
        for seed in (0, 1, 2)
    }
    run_config = load_yaml_mapping(STEERING_CONFIGS / "run.yaml")
    environments = {}
    for raw in run_config["model_environments"]:
        environment = resolve_environment(run_config, raw["id"], device="cpu", cache_dir=None, local_files_only=True)
        environments[raw["id"]] = {
            "uses_cfg": environment.uses_cfg,
            "token_count": environment.token_count,
            "fixed_batch_size": environment.fixed_batch_size,
        }
    strengths = run_config["methods"]["sae"]["strengths"]
    conditions = {
        "tokens": {str(value): condition_token(float(value)) for value in [*strengths, -0.5, 2.0]},
        "sae": [
            sae_condition_name(UNIT, float(s), strategy_token=f"__{strategy}")
            for strategy in ("direct", "contrastive")
            for s in strengths
        ],
        "dense": [dense_condition_name(float(s)) for s in strengths],
    }
    golden.check(
        case,
        {
            "phases": phases,
            "rows": batches,
            "cpu_noise_first8": noise,
            "environments": environments,
            "conditions": conditions,
        },
    )


def _selection_cases(golden: GoldenStore) -> list[BenchmarkCase]:
    by_id = {record.case_id: record for record in load_benchmark()}
    return [by_id[case_id] for case_id in golden.case("bench/selection/per_sample").params["cases"]]


def _per_sample(golden: GoldenStore, case: GoldenCase, tmp_path: Path) -> None:
    del tmp_path
    cases = _selection_cases(golden)
    first = case.inputs()["results"]["sana_student_default|0"]
    sae_group = {name: rows for name, rows in first.items() if name.startswith(f"sae__{UNIT}__direct")}
    neuron_group = {name: rows for name, rows in first.items() if name.startswith("sparse_top_neurons")}
    names = [*first, "sae__x__layer_14__rms__topk__direct__g1p5", "not_a_condition"]
    groups: dict[str, Any] = {}
    for name in names:
        try:
            groups[name] = {"method_group": method_group(name), "parameters": list(condition_parameters(name))}
        except ValueError as exc:
            groups[name] = {"error": str(exc)}
    golden.check(
        case,
        {
            "per_sample_all": select_lightweight_per_sample(sae_group, cases=cases, split="all"),
            "per_sample_dev": select_lightweight_per_sample(sae_group, cases=cases, split="dev"),
            "per_sample_k_tie": select_lightweight_per_sample(neuron_group, cases=cases, split="all"),
            "by_group": select_per_sample_by_group(first, cases=cases, split="all"),
            "operating_point_dev": select_lightweight_operating_point(sae_group, cases=cases, split="dev").to_dict(),
            "operating_point_all": select_lightweight_operating_point(sae_group, cases=cases, split="all").to_dict(),
            "groups": groups,
        },
    )


def _seed_summary(golden: GoldenStore, case: GoldenCase, tmp_path: Path) -> None:
    del tmp_path
    cases = _selection_cases(golden)
    selected = {
        (key.split("|")[0], int(key.split("|")[1])): groups for key, groups in case.inputs()["selected"].items()
    }
    per_seed, coverage = per_seed_metrics(selected, cases)
    summary = summarize_over_seeds(per_seed)
    single = summarize_over_seeds([row for row in per_seed if row["seed"] == 0])
    zero_ref = [dict(row) for row in summary]
    for row in zero_ref:
        if row["method_group"] == "dense":
            row["region_delta_mean"] = 0.0
    valid_checks = {
        "ok": is_valid_row({"mask_valid": True, "error": None, "region_delta": 0.1, "lpips_out": 0.2}),
        "empty_error": is_valid_row({"mask_valid": True, "error": "", "region_delta": 0.1, "lpips_out": 0.2}),
        "mask_none": is_valid_row({"mask_valid": None, "region_delta": 0.1, "lpips_out": 0.2}),
        "nan": is_valid_row({"mask_valid": True, "region_delta": float("nan"), "lpips_out": 0.2}),
        "bool_metric": is_valid_row({"mask_valid": True, "region_delta": True, "lpips_out": 0.2}),
    }
    fields = {
        name: method_fields(name)
        for name in ("dense", "no_intervention", f"sae__{UNIT}__direct", f"sae__{UNIT_B}__contrastive")
    }
    golden.check(
        case,
        {
            "common_population": {
                f"{env}|{seed}": sorted(common_population(groups)) for (env, seed), groups in selected.items()
            },
            "per_seed": per_seed,
            "coverage": coverage,
            "summary": summary,
            "percent_of_dense": percent_of_reference(summary),
            "single_seed_summary": single,
            "zero_reference": percent_of_reference(zero_ref),
            "is_valid_row": valid_checks,
            "method_fields": fields,
        },
    )


def _cli_select_summarize(golden: GoldenStore, case: GoldenCase, tmp_path: Path) -> None:
    benchmark = case.path("inputs/benchmark.jsonl")
    results = case.path("inputs/results")
    for seed_dir in sorted(results.glob("seed-*")):
        for environment_dir in sorted(path for path in seed_dir.iterdir() if path.is_dir()):
            out = tmp_path / "selected" / seed_dir.name / environment_dir.name
            argv = ["bench", "select", "--benchmark", str(benchmark), "--results", str(environment_dir)]
            assert main([*argv, "--per-sample", "--split", "all", "--out", str(out)]) == 0
    argv = ["bench", "summarize-seeds", "--selected-root", str(tmp_path / "selected"), "--benchmark", str(benchmark)]
    assert main([*argv, "--out", str(tmp_path / "summary")]) == 0
    golden.check(case, tmp_path / "selected", file="outputs/selected")
    golden.check(case, tmp_path / "summary", file="outputs/summary")


def _aggregate(golden: GoldenStore, case: GoldenCase, tmp_path: Path) -> None:
    del tmp_path
    targets = set(case.params["targets"])
    cases = [record for record in load_benchmark() if record.target_id in targets]
    result = aggregate_lightweight(
        case.inputs()["table"],
        cases,
        split=case.params["split"],
        n_boot=case.params["n_boot"],
        seed=case.params["seed"],
    )
    golden.check(case, result)


def _metrics(golden: GoldenStore, case: GoldenCase, tmp_path: Path) -> None:
    mask_path = case.path("inputs/mask.png")
    loaded = m.load_mask(mask_path)
    resized = m.load_mask(mask_path, size=(24, 20))
    binary = m.binarize(loaded)
    other = m.binarize(m.load_mask(mask_path, size=(48, 40))) & (np.arange(48)[None, :] < 20)
    tensors: dict[str, Any] = {
        "load_mask": loaded,
        "load_mask_resized": resized,
        "binarize": binary,
        **{f"dilate_r{r}": m.dilate(binary, r) for r in (0, 1, 3)},
        "patch_coverage_4x6": m.patch_coverage(binary, 4, 6),
        "patch_coverage_7x5": m.patch_coverage(binary, 7, 5),
    }
    scalars: dict[str, Any] = {
        "area_fraction": m.area_fraction(binary),
        "iou": m.iou(binary, other),
        "iou_empty": m.iou(np.zeros((3, 3), bool), np.zeros((3, 3), bool)),
        "bbox_margin_0.15": list(m.bbox_with_margin(binary, 0.15)),
        "bbox_margin_2.0": list(m.bbox_with_margin(binary, 2.0)),
    }
    source = synthetic_rgb(40, 48, seed=130)
    steered = synthetic_rgb(40, 48, seed=131)
    scorer = FakeRegionScorer()
    dilated = m.dilate(binary, 3)
    bbox = m.bbox_with_margin(binary, 0.15)
    scalars["region_delta"] = region_delta(scorer, source, steered, bbox, "red dress")
    scalars["leakage_delta"] = leakage_delta(scorer, source, steered, dilated, "red dress")
    scalars["batched_region"] = batched_region_deltas(
        scorer, [source, steered], [steered, source], [bbox, bbox], ["red dress", "blue car"], batch_size=3
    )
    region, leakage = batched_region_and_leakage_deltas(
        scorer,
        [source, steered],
        [steered, source],
        [bbox, bbox],
        [dilated, dilated],
        ["red dress", "blue car"],
        batch_size=2,
    )
    scalars["batched_region_and_leakage"] = {"region": region, "leakage": leakage}
    tensors["gray_out"] = np.asarray(gray_out(steered, dilated), dtype=np.uint8)
    lpips = fake_lpips_outside()
    outside = ~dilated
    scalars["lpips_outside_many"] = lpips.outside_lpips_many(
        [source, steered], [steered, steered], [outside, outside], batch_size=2
    )
    scalars["lpips_outside_empty"] = lpips.outside_lpips(source, steered, np.zeros_like(outside))
    scalars["object_persistence"] = {
        "none": object_persistence(binary, None, 0.005),
        "found": object_persistence(binary, other, 0.005),
        "tiny": object_persistence(binary, np.zeros_like(binary), 0.005),
    }
    instance_masks = np.stack([binary, other, ~binary]).astype(np.float32) * 0.9
    tensors["combine_instances_t0.5"] = combine_instance_masks(instance_masks, np.array([0.7, 0.2, 0.4]), 0.5)
    tensors["combine_instances_none"] = combine_instance_masks(instance_masks, np.array([0.1, 0.2, 0.4]), 0.5)
    save_mask(binary, tmp_path / "saved.png")
    tensors["save_mask_roundtrip"] = np.asarray(Image.open(tmp_path / "saved.png"), dtype=np.uint8)
    golden.check(case, {key: torch.from_numpy(np.array(value)) for key, value in tensors.items()})
    golden.check(case, scalars, file="outputs.json")


def _evaluate(golden: GoldenStore, case: GoldenCase, tmp_path: Path) -> None:
    cases = [record for record in load_benchmark() if record.split == "dev"][:3]
    root = case.path("inputs/run")
    condition = f"sae__{UNIT}__direct__rho0p3"
    config = EvalConfig.from_dict(yaml.safe_load((STEERING_CONFIGS / "evaluation.yaml").read_text(encoding="utf-8")))
    assert config.__dict__ == case.params["eval_config"]
    outputs = {}
    for name in (condition, "prompt_rewrite", "no_intervention"):
        out_path = tmp_path / f"eval_{name}.jsonl"
        written = evaluate_condition(
            cases,
            root,
            name,
            config,
            out_path,
            [0, 1],
            siglip=FakeRegionScorer(),
            lpips_outside=fake_lpips_outside(),
            progress=False,
            row_batch_size=4,
            siglip_batch_size=3,
            lpips_batch_size=2,
        )
        outputs[name] = {
            "written": written,
            "rows": [json.loads(line) for line in out_path.read_text().splitlines() if line.strip()],
        }
    first = cases[0].case_id
    paths = {
        "steered_prompt_rewrite": steered_path(root, "prompt_rewrite", first, 0).relative_to(root).as_posix(),
        "steered_no_intervention": steered_path(root, "no_intervention", first, 0).relative_to(root).as_posix(),
        "mask_prompt_rewrite": steered_mask_path(root, "prompt_rewrite", first, 0).relative_to(root).as_posix(),
    }
    golden.check(case, {"conditions": outputs, "paths": paths}, file="outputs.json")


def _oracle_dense(golden: GoldenStore, case: GoldenCase, tmp_path: Path) -> None:
    del tmp_path
    cases = [record for record in load_benchmark() if record.split == "dev"][:3]
    root = case.path("inputs/run")
    batch = [
        CaseSeed(case=cases[0], seed=0),
        CaseSeed(case=cases[1], seed=0),
        CaseSeed(case=cases[2], seed=1),
        CaseSeed(case=cases[2], seed=1, padding=True),
    ]
    environment = ModelEnvironment(
        environment_id="golden",
        family="sana",
        adapter_name="sana_teacher",
        model_config={},
        inference={"num_inference_steps": 2, "guidance_scale": 4.5},
        fixed_batch_size=4,
        token_grid=(4, 4),
    )
    assert environment.uses_cfg is case.params["uses_cfg"]
    source_masks, source_active = load_token_masks(root, batch, environment, target=False)
    target_masks, target_active = load_token_masks(root, batch, environment, target=True)
    inputs = case.inputs()
    source = conditional_rows(inputs["captured_cfg"], 4, environment.uses_cfg)
    target = inputs["target"]
    source_means, source_mean_active = masked_means(source, source_masks)
    target_means, target_mean_active = masked_means(target, target_masks)
    directions = target_means - source_means
    active = source_active & target_active & source_mean_active & target_mean_active
    active &= directions.square().sum(dim=1) > 0
    golden.check(
        case,
        {
            "source_masks": source_masks,
            "target_masks": target_masks,
            "source_active": source_active,
            "target_active": target_active,
            "source_means": source_means,
            "target_means": target_means,
            "directions": directions,
            "active": active,
            "expand_cfg_masks": expand_cfg(source_masks, environment),
        },
    )
    # The digests are informational in the manifest (float32 bytes differ across CPUs); the ported digest must
    # reproduce the recorded digests from the recorded directions.
    recorded = case.outputs("outputs.safetensors")["directions"]
    assert [direction_digest(row) for row in recorded] == case.outputs("outputs.json")["direction_sha256"]
    golden.check(
        case,
        {
            "direction_sha256": [direction_digest(row) for row in directions],
            "mean_active": {"source": source_mean_active.tolist(), "target": target_mean_active.tolist()},
        },
        file="outputs.json",
    )


RUNNERS: dict[str, Runner] = {
    "bench/build/benchmark_jsonl": _build,
    "bench/runner/phases_seeds_batches": _phases_seeds_batches,
    "bench/runner/oracle_dense_directions": _oracle_dense,
    "bench/selection/per_sample": _per_sample,
    "bench/summary/seed_summary": _seed_summary,
    "bench/summary/cli_select_summarize": _cli_select_summarize,
    "bench/summary/aggregate_lightweight": _aggregate,
    "bench/metrics/masks_region_preservation": _metrics,
    "bench/evaluate/lightweight_condition": _evaluate,
}


def test_every_case_has_a_runner(golden: GoldenStore) -> None:
    assert set(golden.ids("bench/")) == set(RUNNERS)
    assert len(RUNNERS) == 9


@pytest.mark.parametrize("case_id", CASE_IDS)
def test_bench_case(golden: GoldenStore, case_id: str, tmp_path: Path) -> None:
    RUNNERS[case_id](golden, golden.case(case_id), tmp_path)
