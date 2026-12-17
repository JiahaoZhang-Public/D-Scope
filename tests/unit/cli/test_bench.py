"""``dscope bench`` (argument handling; the library functions are tested in ``tests/unit/bench``)."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from dscope.bench import calibrate as calibrate_module
from dscope.bench import evaluate as evaluate_module
from dscope.bench import generate as generate_module
from dscope.bench.metrics import preservation, region_score, segmentation
from dscope.bench.runs import ref_dir
from dscope.bench.schema import BenchmarkCase, save_cases
from dscope.cli import bench as bench_cli
from dscope.cli import main

ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / "configs" / "paper" / "steering_benchmark" / "run.yaml"
PROTOCOL = ROOT / "configs" / "paper" / "steering_benchmark" / "protocol.yaml"
TEASER = ROOT / "configs" / "paper" / "teaser" / "run.yaml"
UNIT = "sana_sprint_0.6b__layer_14__mean_center_mean__vanilla_l1"


def _case(case_id: str, *, difficulty: str = "under-specified", topic: str = "color") -> BenchmarkCase:
    return BenchmarkCase(
        case_id=case_id,
        topic=topic,
        target_id=case_id.rsplit("-", 1)[0],
        difficulty=difficulty,
        split="dev",
        source_prompt=f"a dress ({case_id})",
        region_concept="dress",
        steering_instruction="make the dress red",
        target_concept="red dress",
        source_conflict_concept=None if difficulty == "under-specified" else "blue dress",
        target_prompt=f"a red dress ({case_id})",
        vqa_target_question="Is the dress red?",
        vqa_source_question=None if difficulty == "under-specified" else "Is the dress blue?",
    )


CASES = [_case("color-001-ctx01"), _case("color-001-ctx06", difficulty="explicit-conflict")]


def _row(case_id: str, region: float, lpips: float, *, seed: int = 0) -> dict[str, Any]:
    return {
        "case_id": case_id,
        "seed": seed,
        "mask_valid": True,
        "region_delta": region,
        "lpips_out": lpips,
        "error": None,
    }


def _benchmark(tmp_path: Path) -> Path:
    path = tmp_path / "benchmark.jsonl"
    save_cases(CASES, path)
    return path


def _write_results(directory: Path, rows_by_condition: dict[str, list[dict[str, Any]]]) -> None:
    directory.mkdir(parents=True)
    for condition, rows in rows_by_condition.items():
        (directory / f"{condition}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))


def test_bench_group_lists_its_commands(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["bench"]) == 0
    text = capsys.readouterr().out
    for command in ("build", "validate-data", "validate-run", "calibrate", "generate", "masks", "evaluate"):
        assert command in text
    for command in ("select", "summarize-seeds", "table"):
        assert command in text


def test_build_and_validate_data(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["bench", "build", "--out", str(tmp_path / "data")]) == 0
    assert "built 1000 cases" in capsys.readouterr().out
    assert main(["bench", "validate-data", "--benchmark", str(tmp_path / "data" / "benchmark.jsonl")]) == 0
    assert main(["bench", "validate-data"]) == 0
    assert "OK: 1000 cases" in capsys.readouterr().out
    assert main(["bench", "validate-data", "--benchmark", str(_benchmark(tmp_path))]) == 1


def test_validate_run_reports_completeness(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = main(
        ["bench", "validate-run", "--run", str(tmp_path), "--benchmark", str(_benchmark(tmp_path)), "--seeds", "0"]
    )
    assert code == 1
    report = json.loads(capsys.readouterr().out)
    assert report["missing_references"]["count"] == 8


def test_cli_selects_per_sample_then_summarizes_seeds(tmp_path: Path) -> None:
    benchmark = _benchmark(tmp_path)
    ids = [case.case_id for case in CASES]
    for seed, shift in ((0, 0.0), (1, 0.02)):
        results = tmp_path / "results" / f"seed-{seed}"
        _write_results(
            results,
            {
                "steering_vector__rho0p1": [
                    _row(ids[0], 0.3 + shift, 0.2, seed=seed),
                    _row(ids[1], 0.3, 0.2, seed=seed),
                ],
                f"sae__{UNIT}__direct__rho0p1": [_row(ids[0], 0.1, 0.1, seed=seed), _row(ids[1], 0.2, 0.1, seed=seed)],
                f"sae__{UNIT}__direct__rho0p5": [_row(ids[0], 0.2, 0.3, seed=seed), _row(ids[1], 0.1, 0.1, seed=seed)],
            },
        )
        selected = tmp_path / "selected" / f"seed-{seed}" / "env"
        common = ["--benchmark", str(benchmark), "--results", str(results)]
        assert main(["bench", "select", "--per-sample", *common, "--out", str(selected)]) == 0
        assert sorted(path.name for path in selected.iterdir()) == ["dense.jsonl", f"sae__{UNIT}__direct.jsonl"]

    out = tmp_path / "summary"
    argv = ["bench", "summarize-seeds", "--selected-root", str(tmp_path / "selected"), "--benchmark", str(benchmark)]
    assert main([*argv, "--out", str(out)]) == 0

    with (out / "method_summary.csv").open(newline="", encoding="utf-8") as handle:
        summary = {
            row["method_group"]: row
            for row in csv.DictReader(handle)
            if row["difficulty_group"] == row["topic_group"] == "all"
        }
    sae = summary[f"sae__{UNIT}__direct"]
    assert float(sae["region_delta_mean"]) == pytest.approx(0.2)
    assert float(sae["region_delta_std"]) == pytest.approx(0.0)
    assert float(summary["dense"]["region_delta_std"]) == pytest.approx(0.01 / math.sqrt(2))
    assert float(sae["region_delta_pct_of_dense"]) == pytest.approx(100 * 0.2 / 0.305)
    assert (out / "per_seed_metrics.csv").is_file() and (out / "case_coverage.csv").is_file()


def test_select_operating_point_and_modes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    benchmark = _benchmark(tmp_path)
    results = tmp_path / "results"
    ids = [case.case_id for case in CASES]
    _write_results(
        results,
        {
            "steering_vector__rho0p1": [_row(ids[0], 0.1, 0.1), _row(ids[1], 0.1, 0.1)],
            "steering_vector__rho0p2": [_row(ids[0], 0.3, 0.1), _row(ids[1], 0.3, 0.1)],
            "other__rho0p9": [_row(ids[0], 0.9, 0.1), _row(ids[1], 0.9, 0.1)],
        },
    )
    common = ["bench", "select", "--benchmark", str(benchmark), "--results", str(results)]
    out = tmp_path / "point.json"
    assert main([*common, "--lightweight", "--prefix", "steering_vector", "--out", str(out)]) == 0
    point = json.loads(out.read_text(encoding="utf-8"))
    assert point["condition"] == "steering_vector__rho0p2" and point["selection_split"] == "dev"
    capsys.readouterr()
    with pytest.raises(ValueError, match="--per-sample or --lightweight"):
        main([*common, "--out", str(out)])


def _summary_csv(path: Path) -> None:
    from dscope.bench.tables import DEFAULT_LAYOUT

    rows = []
    for environment in DEFAULT_LAYOUT["environments"]:
        for baseline in DEFAULT_LAYOUT["baselines"]:
            group = baseline["method_group"]
            rows.append((environment["id"], group, group, "shared", "shared"))
        for family in DEFAULT_LAYOUT["families"]:
            for normalization in DEFAULT_LAYOUT["normalizations"]:
                for strategy in ("direct", "contrastive"):
                    group = f"sae__u__layer_14__{normalization['id']}__{family['id']}__{strategy}"
                    rows.append((environment["id"], group, family["id"], normalization["id"], strategy))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "environment",
                "method_group",
                "family",
                "normalization",
                "retrieval",
                "difficulty_group",
                "topic_group",
                "n_seeds",
                "region_delta_mean",
                "region_delta_std",
                "lpips_out_mean",
                "lpips_out_std",
            ]
        )
        for index, row in enumerate(rows):
            writer.writerow([*row, "all", "all", 3, 0.001 * index, 0.0001, 0.1, 0.002])


def test_table_renders_latex_and_markdown(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    summary = tmp_path / "method_summary.csv"
    _summary_csv(summary)
    assert main(["bench", "table", "--summary", str(summary)]) == 0
    latex = capsys.readouterr().out
    assert latex.count(r"\SteeringResult{") == 216
    out = tmp_path / "tables" / "tab1.md"
    layout = ROOT / "configs" / "paper" / "steering_benchmark" / "tables.yaml"
    assert (
        main(
            [
                "bench",
                "table",
                "--summary",
                str(summary),
                "--layout",
                str(layout),
                "--format",
                "markdown",
                "--out",
                str(out),
            ]
        )
        == 0
    )
    assert out.read_text(encoding="utf-8").startswith("| Method | Input |")


def test_evaluate_requires_the_lightweight_flag(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="--lightweight"):
        main(["bench", "evaluate", "--run", str(tmp_path), "--condition", "x"])


def test_evaluate_scores_conditions_with_one_model_load(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    loads: list[str] = []
    seen: list[dict[str, Any]] = []

    class Scorer:
        def __init__(self, model: str, **kwargs: Any) -> None:
            loads.append(model)
            self.kwargs = kwargs

    def fake_evaluate(
        cases: list[Any], root: Any, condition: str, cfg: Any, out: str, seeds: list[int], **kwargs: Any
    ) -> int:
        seen.append(
            {"cases": [case.case_id for case in cases], "condition": condition, "out": out, "cfg": cfg, **kwargs}
        )
        return len(cases)

    monkeypatch.setattr(region_score, "SiglipScorer", Scorer)
    monkeypatch.setattr(preservation, "LpipsOutside", lambda: "lpips")
    monkeypatch.setattr(evaluate_module, "evaluate_condition", fake_evaluate)
    config = tmp_path / "evaluation.yaml"
    config.write_text("dilation_px: 3\nseg_model: x\n", encoding="utf-8")
    argv = ["bench", "evaluate", "--run", str(tmp_path), "--condition", "a", "b", "--lightweight", "--split", "all"]
    argv += ["--benchmark", str(_benchmark(tmp_path)), "--config", str(config), "--siglip-revision", "rev"]

    assert main([*argv, "--limit", "1", "--siglip-batch-size", "8", "--lpips-batch-size", "4"]) == 0

    assert loads == ["google/siglip2-so400m-patch16-384"]
    assert [item["condition"] for item in seen] == ["a", "b"]
    assert seen[0]["cases"] == ["color-001-ctx01"]
    assert seen[0]["out"] == str(tmp_path / "results" / "a.jsonl")
    assert seen[0]["cfg"].dilation_px == 3 and seen[0]["lpips_outside"] == "lpips"
    assert (seen[0]["siglip_batch_size"], seen[0]["lpips_batch_size"], seen[0]["row_batch_size"]) == (8, 4, 1)
    assert '"stage": "evaluation"' in capsys.readouterr().out


def test_masks_segment_references_with_aliases(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls: list[dict[str, Any]] = []

    class Segmenter:
        def __init__(self, model: str, **kwargs: Any) -> None:
            calls.append({"model": model, **kwargs})

        def segment_many_with_fallbacks(
            self, images: list[Any], concepts: list[str], fallbacks: list[Any], *, batch_size: int
        ) -> tuple[list[np.ndarray], list[str]]:
            calls.append({"concepts": concepts, "fallbacks": fallbacks, "batch_size": batch_size})
            return [np.ones((4, 4), dtype=bool) for _ in images], ["dress"] * len(images)

    monkeypatch.setattr(segmentation, "Sam3Segmenter", Segmenter)
    for case in CASES:
        directory = tmp_path / "run" / "references" / case.case_id / "seed0"
        directory.mkdir(parents=True)
        Image.new("RGB", (4, 4)).save(directory / "source.png")
        Image.new("RGB", (4, 4)).save(directory / "target.png")
    aliases = tmp_path / "aliases.yaml"
    aliases.write_text("aliases:\n  dress: [gown, dress]\n", encoding="utf-8")
    argv = ["bench", "masks", "--run", str(tmp_path / "run"), "--benchmark", str(_benchmark(tmp_path)), "--seeds", "0"]

    assert main([*argv, "--prompt-aliases", str(aliases), "--batch-size", "4", "--seg-revision", "rev"]) == 0

    assert calls[0] == {
        "model": "facebook/sam3",
        "score_threshold": 0.5,
        "revision": "rev",
        "cache_dir": None,
        "local_files_only": False,
    }
    assert calls[1]["concepts"] == ["dress"] * 4 and calls[1]["fallbacks"] == [("gown",)] * 4
    assert (tmp_path / "run" / "references" / "color-001-ctx06" / "seed0" / "mask_target.png").is_file()
    assert main([*argv, "--source-only"]) == 0
    assert len(calls) == 3  # masks exist: nothing left to segment


def test_calibrate_uses_development_cases_or_the_run_config(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls: list[dict[str, Any]] = []

    def fake(environment: Any, cases: list[Any], **kwargs: Any) -> dict[str, Any]:
        calls.append({"environment": environment, "cases": cases, **kwargs})
        return {"ok": True}

    monkeypatch.setattr(calibrate_module, "calibrate_benchmark_residual_rms", fake)
    base = ["bench", "calibrate", "--device", "cpu", "--local-files-only", "--output", str(tmp_path / "r.json")]
    assert main([*base, "--protocol", str(RUN), "--environment", "sana_student_default", "--seeds", "0"]) == 0
    assert len(calls[0]["cases"]) == 200 and {case.split for case in calls[0]["cases"]} == {"dev"}
    assert calls[0]["seeds"] == [0] and calls[0]["family"] == "sana"
    assert (calls[0]["layer"], calls[0]["hook_mode"]) == (14, "block_output")
    assert calls[0]["environment"].environment_id == "sana_student_default"

    assert (
        main([*base, "--protocol", str(PROTOCOL), "--run-config", str(TEASER), "--family", "nitro", "--limit", "5"])
        == 0
    )
    assert len(calls[1]["cases"]) == 5 and calls[1]["seeds"] == [42]
    assert calls[1]["environment"].environment_id == "run1_nitro" and calls[1]["family"] == "nitro"
    assert calls[1]["environment"].model_config["load_vae"] is False
    with pytest.raises(ValueError, match="--environment and --seeds"):
        main([*base, "--protocol", str(RUN)])
    with pytest.raises(ValueError, match="--family"):
        main([*base, "--protocol", str(PROTOCOL), "--run-config", str(TEASER)])


def _generate_argv(tmp_path: Path, *extra: str) -> list[str]:
    return [
        "bench",
        "generate",
        "--protocol",
        str(RUN),
        "--environment",
        "sana_student_default",
        "--device",
        "cpu",
        "--run",
        str(tmp_path / "run"),
        "--references-run",
        str(tmp_path / "refs"),
        *extra,
    ]


def _residual_rms(tmp_path: Path) -> Path:
    path = tmp_path / "rms.json"
    path.write_text(
        json.dumps(
            {
                "record_schema": "e303-run1-residual-rms.v1",
                "environment_id": "sana_student_default",
                "layer": 14,
                "hook_mode": "block_output",
                "hook_invocations_per_generation": 2,
                "inference": {
                    "num_inference_steps": 2,
                    "guidance_scale": 4.5,
                    "max_timesteps": 1.5708,
                    "intermediate_timesteps": 1.3,
                },
                "residual_rms_l2_by_step": [363.5, 378.5],
            }
        ),
        encoding="utf-8",
    )
    return path


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (("--method", "steering_vector", "--rho", "0.1"), "require --residual-rms"),
        (("--method", "prompt_rewrite", "--reuse-source-reference"), "valid only for no_intervention"),
        (("--method", "prompt_rewrite", "--no-images"), "--no-images requires --score"),
        (("--method", "references", "--score"), "not to references"),
        (("--method", "no_intervention", "--score"), "only with --reuse-source-reference"),
    ],
)
def test_generate_rejects_invalid_argument_combinations(tmp_path: Path, extra: tuple[str, ...], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        main(_generate_argv(tmp_path, *extra))


def test_generate_sae_passes_units_strengths_and_calibration(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls: list[dict[str, Any]] = []

    def fake_worker(protocol: Any, environment: Any, cases: list[Any], **kwargs: Any) -> dict[str, int]:
        calls.append({"environment": environment, "cases": cases, **kwargs})
        return {"generated": 1, "skipped": 0}

    monkeypatch.setattr(generate_module, "generate_sae_worker", fake_worker)
    units = ROOT / "configs" / "paper" / "steering_benchmark" / "units.yaml"
    argv = _generate_argv(
        tmp_path,
        "--method",
        "sae_single_feature",
        "--units",
        str(units),
        "--unit",
        UNIT,
        "--sae",
        "best.pt",
        "--feature-index",
        "manifest.json",
        "--retrieval-strategy",
        "contrastive",
        "--residual-rms",
        str(_residual_rms(tmp_path)),
        "--rhos",
        "0.05",
        "0.1",
        "--seeds",
        "0",
        "--limit",
        "16",
    )

    assert main(argv) == 0

    call = calls[0]
    assert len(call["cases"]) == 16 and call["cases"][0].case_id == "color-001-ctx01"
    assert call["strengths"] == [0.05, 0.1] and call["residual_rms_by_step"] == [363.5, 378.5]
    assert call["retrieval_strategy"] == "contrastive" and call["seeds"] == [0]
    assert call["png_compress_level"] == 0 and call["png_writer_threads"] == 4
    assert call["assets"] == [
        {
            "unit_id": UNIT,
            "checkpoint_path": "best.pt",
            "checkpoint_sha256": "279f2c059ba7340cb945d77177ce2706bf501508f4561c4db4d73afe399d7078",
            "feature_index_path": "manifest.json",
            "feature_index_sha256": "b85d57bcd7504f18216d14b9893656f02de255750068e23a88ea03bd611118af",
        }
    ]
    assert "batch_callback" not in call
    with pytest.raises(ValueError, match="--units, --unit, --sae"):
        main([item for item in argv if item != "--units" and item != str(units)])


def test_generate_scores_in_memory_with_the_protocol_evaluator(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls: list[dict[str, Any]] = []
    scorers: list[Any] = []

    class Scorer:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs
            self.closed = False
            scorers.append(self)

        def score_batch(self, *_args: Any) -> None: ...

        def finish_condition(self, _condition: str) -> None: ...

        def is_complete(self, _condition: str) -> bool:
            return False

        def close(self) -> None:
            self.closed = True

    def fake_dense(protocol: Any, environment: Any, cases: list[Any], **kwargs: Any) -> dict[str, int]:
        calls.append(kwargs)
        return {"generated": 0, "skipped": 0}

    monkeypatch.setattr(evaluate_module, "InMemoryScorer", Scorer)
    monkeypatch.setattr(generate_module, "generate_dense_conditions", fake_dense)
    argv = _generate_argv(
        tmp_path,
        "--method",
        "steering_vector",
        "--residual-rms",
        str(_residual_rms(tmp_path)),
        "--rho",
        "0.3",
        "--seeds",
        "0",
        "--case-id",
        "color-001-ctx01",
        "--score",
        "--no-images",
        "--lpips-batch-size",
        "32",
        "--score-buffer-size",
        "1000",
    )

    assert main(argv) == 0

    scorer = scorers[0]
    assert scorer.closed
    assert scorer.kwargs["seeds"] == [0] and [case.case_id for case in scorer.kwargs["cases"]] == ["color-001-ctx01"]
    assert (
        scorer.kwargs["lpips_batch_size"],
        scorer.kwargs["score_buffer_size"],
        scorer.kwargs["siglip_batch_size"],
    ) == (
        32,
        1000,
        64,
    )
    assert scorer.kwargs["references"] == str(tmp_path / "refs") and scorer.kwargs["output"] == str(tmp_path / "run")
    assert calls[0]["write_images"] is False and calls[0]["strengths"] == [0.3]
    assert calls[0]["batch_callback"] == scorer.score_batch
    assert calls[0]["skip_condition"] == scorer.is_complete


def test_relative_references_resolve_from_nested_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    run = Path("benchmark/seed-0/sana_student_default")
    refs = Path("inputs/seed-0")
    case = "color-007-ctx02"
    mask = refs / "references" / case / "seed0" / "mask_source.png"
    mask.parent.mkdir(parents=True)
    Image.new("L", (32, 32), 255).save(mask)
    argv = _generate_argv(Path("."), "--method", "anchors", "--seeds", "0")
    argv[argv.index("--run") + 1] = str(run)
    argv[argv.index("--references-run") + 1] = str(refs)
    assert main(argv) == 0
    assert (ref_dir(run, case, 0) / mask.name).samefile(mask)


def test_generate_registers_anchors(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    registered: list[tuple[str, dict[str, Any]]] = []
    monkeypatch.setattr(
        generate_module,
        "register_no_intervention_reference",
        lambda *_args, **kwargs: registered.append(("no_intervention", kwargs)) or {"generated": 0, "skipped": 0},
    )
    monkeypatch.setattr(
        generate_module,
        "register_prompt_rewrite",
        lambda *_args, **kwargs: registered.append(("prompt_rewrite", kwargs)) or {"generated": 0, "skipped": 0},
    )
    assert main(_generate_argv(tmp_path, "--method", "no_intervention", "--reuse-source-reference")) == 0
    assert main(_generate_argv(tmp_path, "--method", "prompt_rewrite")) == 0
    assert [name for name, _ in registered] == ["no_intervention", "prompt_rewrite"]
    assert registered[0][1]["references_root"] == str(tmp_path / "refs")
    assert json.loads(capsys.readouterr().out.splitlines()[-1]) == {
        "environment": "sana_student_default",
        "generated": 0,
        "method": "prompt_rewrite",
        "skipped": 0,
    }


def test_generate_scores_both_anchors_with_one_scorer(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    scorers: list[Any] = []
    events: list[tuple[str, Any]] = []

    class Scorer:
        def __init__(self, **kwargs: Any) -> None:
            self.closed = False
            scorers.append(self)

        def score_batch(self, *_args: Any) -> None: ...

        def finish_condition(self, _condition: str) -> None: ...

        def is_complete(self, _condition: str) -> bool:
            return False

        def close(self) -> None:
            self.closed = True

    for name in ("register_no_intervention_reference", "register_prompt_rewrite"):
        monkeypatch.setattr(
            generate_module,
            name,
            lambda *_args, _name=name, **kwargs: (
                events.append((_name, kwargs["references_root"])) or {"generated": 0, "skipped": 1}
            ),
        )
    monkeypatch.setattr(evaluate_module, "InMemoryScorer", Scorer)
    monkeypatch.setattr(
        evaluate_module,
        "score_reference_anchor",
        lambda scorer, condition, *, image_name: events.append((condition, (scorer, image_name))) or 0,
    )

    assert main(_generate_argv(tmp_path, "--method", "anchors", "--seeds", "0", "--score")) == 0

    assert len(scorers) == 1 and scorers[0].closed
    refs = str(tmp_path / "refs")
    assert events == [
        ("register_no_intervention_reference", refs),
        ("no_intervention", (scorers[0], "source.png")),
        ("register_prompt_rewrite", refs),
        ("prompt_rewrite", (scorers[0], "target.png")),
    ]


def test_load_strengths_by_unit_and_prompt_aliases(tmp_path: Path) -> None:
    path = tmp_path / "selected.yaml"
    path.write_text("strengths_by_unit:\n  unit-a: [0.1]\n  unit-b: [0.2]\n", encoding="utf-8")
    assert bench_cli._load_strengths_by_unit(str(path)) == {"unit-a": [0.1], "unit-b": [0.2]}
    assert bench_cli._load_strengths_by_unit(None) is None
    aliases = ROOT / "configs" / "paper" / "steering_benchmark" / "segmentation_aliases.yaml"
    loaded = bench_cli._load_prompt_aliases(str(aliases))
    assert loaded["cardboard box"] == ("moving box", "box") and len(loaded) == 20
    bad = tmp_path / "bad.yaml"
    bad.write_text("aliases:\n  dress: []\n", encoding="utf-8")
    with pytest.raises(ValueError, match="non-empty string list"):
        bench_cli._load_prompt_aliases(str(bad))


def test_generate_reads_the_run_config_population(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    seen: list[dict[str, Any]] = []
    monkeypatch.setattr(
        generate_module,
        "generate_references",
        lambda protocol, environment, cases, **kwargs: (
            seen.append({"environment": environment, "cases": cases, **kwargs}) or {"generated": 0, "skipped": 0}
        ),
    )
    argv = ["bench", "generate", "--protocol", str(PROTOCOL), "--run-config", str(TEASER), "--family", "sana"]
    assert main([*argv, "--method", "references", "--run", str(tmp_path), "--device", "cpu", "--limit", "3"]) == 0
    assert seen[0]["seeds"] == [42] and len(seen[0]["cases"]) == 3
    assert seen[0]["environment"].environment_id == "run1_sana" and seen[0]["environment"].model_config["load_vae"]
    with pytest.raises(ValueError, match="--phase must be all"):
        main([*argv, "--method", "references", "--run", str(tmp_path), "--phase", "test"])
