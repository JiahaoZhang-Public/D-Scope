"""``dscope bench``: the FSGS-Bench steering benchmark (paper Sec. 4.3, Fig. 4, Tab. 1, App. D).

- ``build`` / ``validate-data``: compile and check the benchmark records.
- ``calibrate``: measure the per-step residual RMS ``R(t)`` of relative-L2 steering.
- ``generate``: references, anchors (``no_intervention``, ``prompt_rewrite`` =
  Oracle Prompt), Oracle Dense (``steering_vector``) or SAE-feature conditions;
  ``--score`` evaluates the images in memory as the paper run did.
- ``masks``: SAM 3 region masks of the references (or of steered images).
- ``evaluate``: Region SigLIP Delta and LPIPS-out of run-directory conditions.
- ``validate-run``: report missing reference and condition files.
- ``select``: per-sample strength selection (``--per-sample``) or one operating
  point per method (``--lightweight``).
- ``summarize-seeds``: seed means, mean +- SD over seeds, share of Oracle Dense.
- ``table``: render Tab. 1 from the method summary.

See ``docs/reproduce.md`` for the scoring protocol. ``--benchmark`` and
``--specs`` default to the packaged benchmark data (``dscope.bench.data``).
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import yaml

from dscope.cli._common import add_group, add_strict_command

DEFAULT_SEEDS = [0, 1, 2]
_METHODS = (
    "references",
    "no_intervention",
    "prompt_rewrite",
    "anchors",
    "steering_vector",
    "sae_single_feature",
)
_METHOD_HELP = (
    "references: source and target images; no_intervention: the unsteered anchor; "
    "prompt_rewrite: the Oracle Prompt baseline (target prompt, same noise); "
    "anchors: both anchors from the references, scored by one scorer as in the paper run; "
    "steering_vector: Oracle Dense (source/target activation difference); "
    "sae_single_feature: retrieved SAE features"
)


def register(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Add the ``bench`` group and its commands."""
    commands = add_group(
        subparsers, "bench", help_text="Build, run, evaluate and summarize the FSGS steering benchmark."
    )
    _register_data(commands)
    _register_generation(commands)
    _register_evaluation(commands)
    _register_summary(commands)


def _add_benchmark(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--benchmark", default=None, help="Benchmark JSONL (default: the packaged benchmark.jsonl).")


def _register_data(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    build = add_strict_command(
        commands, "build", help_text="Compile the target specs into benchmark.jsonl and splits.json.", handler=_build
    )
    build.add_argument("--specs", default=None, help="Directory of <topic>.yaml specs (default: the packaged specs).")
    build.add_argument("--out", default="data")

    validate = add_strict_command(
        commands, "validate-data", help_text="Validate compiled benchmark records.", handler=_validate_data
    )
    _add_benchmark(validate)

    run = add_strict_command(
        commands, "validate-run", help_text="Check a run directory for missing files.", handler=_validate_run
    )
    run.add_argument("--run", required=True)
    _add_benchmark(run)
    run.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    run.add_argument("--case-id", dest="case_ids", action="append", default=None)
    run.add_argument("--conditions", nargs="*", default=None)


def _register_generation(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    calibrate = add_strict_command(
        commands,
        "calibrate",
        help_text="Calibrate the per-step residual RMS R(t) on unsteered source generations.",
        handler=_calibrate,
    )
    calibrate.add_argument("--protocol", required=True)
    _add_benchmark(calibrate)
    calibrate.add_argument("--environment", default=None, help="Protocol environment (the development cases).")
    calibrate.add_argument("--run-config", default=None, help="Run config: all cases at its seeds (with --family).")
    calibrate.add_argument("--family", choices=["sana", "nitro"], default=None)
    calibrate.add_argument("--seeds", type=int, nargs="+", default=None)
    calibrate.add_argument("--output", required=True)
    calibrate.add_argument("--limit", type=int, default=None)
    calibrate.add_argument("--case-id", dest="case_ids", action="append", default=None)
    calibrate.add_argument("--device", default="cuda")
    calibrate.add_argument("--cache-dir", default=None)
    calibrate.add_argument("--local-files-only", action="store_true")

    generate = add_strict_command(
        commands,
        "generate",
        help_text="Generate the references or one method's conditions of the benchmark.",
        handler=_generate,
    )
    generate.add_argument("--protocol", required=True)
    generate.add_argument("--units", default=None)
    _add_benchmark(generate)
    generate.add_argument("--environment", default=None)
    generate.add_argument("--run-config", default=None)
    generate.add_argument("--family", choices=["sana", "nitro"], default=None)
    generate.add_argument("--method", required=True, choices=list(_METHODS), help=_METHOD_HELP)
    generate.add_argument("--phase", default="all", choices=["development", "frontier", "test", "all"])
    generate.add_argument("--run", required=True)
    generate.add_argument("--references-run", default=None)
    generate.add_argument(
        "--reuse-source-reference",
        action="store_true",
        help="register the paired source image as no_intervention instead of regenerating it "
        "(implied by --method anchors)",
    )
    generate.add_argument("--unit", action="append", default=None)
    generate.add_argument("--sae", action="append", default=None)
    generate.add_argument("--feature-index", action="append", default=None)
    generate.add_argument("--feature-index-sha256", action="append", default=None)
    generate.add_argument("--retrieval-strategy", choices=["direct", "contrastive"], default="direct")
    generate.add_argument("--strengths-by-unit", default=None)
    generate.add_argument("--rho", type=float, default=None)
    generate.add_argument("--rhos", type=float, nargs="+", default=None)
    generate.add_argument("--residual-rms", default=None, help="R(t) calibration record (required for SAE and dense).")
    generate.add_argument("--seeds", type=int, nargs="+", default=None)
    generate.add_argument("--limit", type=int, default=None)
    generate.add_argument("--case-id", dest="case_ids", action="append", default=None)
    generate.add_argument("--device", default="cuda")
    generate.add_argument("--cache-dir", default=None)
    generate.add_argument("--local-files-only", action="store_true")
    generate.add_argument("--png-compress-level", type=int, default=None)
    generate.add_argument("--png-writer-threads", type=int, default=None)
    score = generate.add_argument_group("in-memory scoring (the paper run's evaluator)")
    score.add_argument(
        "--score",
        action="store_true",
        help="score the generated images in memory; rows go to <run>/metrics/<condition>.jsonl",
    )
    score.add_argument("--no-images", action="store_true", help="with --score: do not write steered PNGs")
    score.add_argument("--eval-config", default=None, help="Evaluation constants YAML (default: built-in values).")
    score.add_argument("--siglip-model", default=None, help="Default: the protocol's evaluation.siglip.model.")
    score.add_argument("--siglip-revision", default=None, help="Default: the protocol's evaluation.siglip.revision.")
    score.add_argument("--siglip-batch-size", type=int, default=64)
    score.add_argument("--lpips-batch-size", type=int, default=16)
    score.add_argument("--score-buffer-size", type=int, default=64)

    masks = add_strict_command(
        commands,
        "masks",
        help_text="Segment region masks with SAM 3 (references, or steered images of conditions).",
        handler=_masks,
    )
    masks.add_argument("--run", required=True)
    _add_benchmark(masks)
    masks.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    masks.add_argument("--case-id", dest="case_ids", action="append", default=None)
    masks.add_argument(
        "--condition",
        dest="conditions",
        nargs="+",
        default=None,
        help="segment steered images of these conditions into mask_steered.png; "
        "omit to segment references into mask_source.png",
    )
    masks.add_argument("--seg-model", default="facebook/sam3")
    masks.add_argument("--seg-revision", default=None)
    masks.add_argument("--threshold", type=float, default=0.5)
    masks.add_argument("--prompt-aliases", default=None)
    masks.add_argument("--cache-dir", default=None)
    masks.add_argument("--local-files-only", action="store_true")
    masks.add_argument("--overwrite", action="store_true")
    masks.add_argument("--retry-empty", action="store_true")
    masks.add_argument("--source-only", action="store_true")
    masks.add_argument("--batch-size", type=int, default=1)


def _register_evaluation(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    evaluate = add_strict_command(
        commands,
        "evaluate",
        help_text="Evaluate conditions of a run directory: Region SigLIP Delta and LPIPS-out.",
        handler=_evaluate,
    )
    evaluate.add_argument("--run", required=True)
    evaluate.add_argument("--condition", dest="conditions", nargs="+", required=True, metavar="CONDITION")
    _add_benchmark(evaluate)
    evaluate.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    evaluate.add_argument("--split", default="test", choices=["dev", "test", "all"])
    evaluate.add_argument("--limit", type=int, default=None, help="evaluate only the first N cases (timing/smoke)")
    evaluate.add_argument("--case-id", dest="case_ids", action="append", default=None)
    evaluate.add_argument("--config", default=None, help="Evaluation constants YAML (default: built-in values).")
    evaluate.add_argument("--out", default=None)
    evaluate.add_argument(
        "--lightweight",
        action="store_true",
        help="compute only regional SigLIP delta and outside-mask LPIPS (the only evaluator; required)",
    )
    evaluate.add_argument("--siglip-model", default="google/siglip2-so400m-patch16-384")
    evaluate.add_argument("--siglip-revision", default=None)
    evaluate.add_argument("--row-batch-size", type=int, default=1)
    evaluate.add_argument("--siglip-batch-size", type=int, default=1)
    evaluate.add_argument("--lpips-batch-size", type=int, default=1)
    evaluate.add_argument("--cache-dir", default=None)
    evaluate.add_argument("--local-files-only", action="store_true")


def _register_summary(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    select = add_strict_command(
        commands,
        "select",
        help_text="Select each case-seed's best strength per method (--per-sample), or one operating point.",
        handler=_select,
    )
    _add_benchmark(select)
    select.add_argument(
        "--results", required=True, help="Directory of <condition>.jsonl, or a Parquet file with a condition column."
    )
    select.add_argument("--prefix", default=None)
    select.add_argument("--lightweight", action="store_true", help="freeze one operating point (region, LPIPS rule)")
    select.add_argument(
        "--per-sample",
        action="store_true",
        help="select each case-seed's best strength within every method group; --out is a directory",
    )
    select.add_argument("--split", default=None, choices=["dev", "all"])
    select.add_argument("--out", required=True)

    summarize = add_strict_command(
        commands,
        "summarize-seeds",
        help_text="Seed means, mean +- SD over seeds, and share of Oracle Dense.",
        handler=_summarize_seeds,
    )
    summarize.add_argument("--selected-root", required=True, help="<root>/seed-<seed>/<environment>/<group>.jsonl")
    _add_benchmark(summarize)
    summarize.add_argument("--out", required=True)

    table = add_strict_command(
        commands,
        "table",
        help_text="Render Tab. 1 (tab:steering-main) from method_summary.csv.",
        handler=_table,
    )
    table.add_argument("--summary", required=True, help="method_summary.csv written by summarize-seeds.")
    table.add_argument("--layout", default=None, help="tables.yaml (default: the built-in Tab. 1 layout).")
    table.add_argument("--format", choices=["latex", "markdown"], default="latex")
    table.add_argument("--out", default=None)


def _benchmark_path(value: str | None) -> Path:
    from dscope.bench.data import benchmark_path

    return Path(value) if value else benchmark_path()


def _load_config(path: str | None) -> dict[str, Any]:
    if path and Path(path).exists():
        with open(path, encoding="utf-8") as f:
            loaded = yaml.safe_load(f) or {}
        if not isinstance(loaded, dict):
            raise TypeError(f"expected a YAML mapping: {path}")
        return loaded
    return {}


def _load_strengths_by_unit(path: str | None) -> dict[str, list[float]] | None:
    from dscope.models.environment import load_yaml_mapping

    if path is None:
        return None
    raw = load_yaml_mapping(path)
    values = raw.get("strengths_by_unit", raw)
    if not isinstance(values, dict) or not values:
        raise TypeError("strengths-by-unit must be a non-empty mapping")
    result: dict[str, list[float]] = {}
    for unit_id, strengths in values.items():
        if not isinstance(strengths, list) or not strengths:
            raise TypeError(f"strengths for {unit_id} must be a non-empty list")
        result[str(unit_id)] = [float(value) for value in strengths]
    return result


def _load_prompt_aliases(path: str | None) -> dict[str, tuple[str, ...]]:
    if path is None:
        return {}
    config = _load_config(path)
    raw = config.get("aliases", config)
    if not isinstance(raw, dict):
        raise TypeError("segmentation prompt aliases must be a mapping")
    aliases: dict[str, tuple[str, ...]] = {}
    for concept, values in raw.items():
        if not isinstance(concept, str) or not concept.strip():
            raise ValueError("segmentation alias keys must be non-empty strings")
        if isinstance(values, str):
            values = [values]
        if (
            not isinstance(values, list)
            or not values
            or not all(isinstance(value, str) and value.strip() for value in values)
        ):
            raise ValueError(f"segmentation aliases for {concept!r} must be a non-empty string list")
        aliases[concept] = tuple(dict.fromkeys(value.strip() for value in values if value.strip() != concept))
    return aliases


def _peak_memory() -> tuple[int, int]:
    import torch

    if not torch.cuda.is_available():
        return 0, 0
    return int(torch.cuda.max_memory_allocated()), int(torch.cuda.max_memory_reserved())


def _build(args: argparse.Namespace) -> int:
    from dscope.bench.build import build
    from dscope.bench.data import specs_dir

    cases, splits = build(args.specs or specs_dir(), args.out)
    print(f"built {len(cases)} cases -> {args.out}/benchmark.jsonl")
    print(f"dev targets: {len(splits['dev_targets'])}, test targets: {len(splits['test_targets'])}")
    return 0


def _validate_data(args: argparse.Namespace) -> int:
    from dscope.bench.schema import load_cases, validate_dataset

    cases = load_cases(_benchmark_path(args.benchmark))
    errs = validate_dataset(cases)
    if errs:
        print("\n".join(errs))
        return 1
    print(f"OK: {len(cases)} cases pass all invariants")
    return 0


def _validate_run(args: argparse.Namespace) -> int:
    from dscope.bench.cases import filter_case_ids
    from dscope.bench.runs import validate_run
    from dscope.bench.schema import load_cases

    cases = filter_case_ids(load_cases(_benchmark_path(args.benchmark)), args.case_ids)
    report = validate_run(args.run, [c.case_id for c in cases], args.seeds, args.conditions or None)
    print(json.dumps(report, indent=2))
    return 0 if report["complete"] else 1


def _calibrate(args: argparse.Namespace) -> int:
    from dscope.bench.calibrate import calibrate_benchmark_residual_rms
    from dscope.bench.cases import cases_for_phase, filter_case_ids
    from dscope.bench.environments import resolve_run_environment
    from dscope.bench.schema import load_cases
    from dscope.models.environment import load_yaml_mapping, resolve_environment

    protocol = load_yaml_mapping(args.protocol)
    cases = load_cases(_benchmark_path(args.benchmark))
    if args.run_config:
        if not args.family:
            raise ValueError("run-config calibration requires --family")
        run_config = load_yaml_mapping(args.run_config)
        environment = resolve_run_environment(
            protocol,
            run_config,
            args.family,
            device=args.device,
            cache_dir=args.cache_dir,
            local_files_only=args.local_files_only,
            load_vae=False,
        )
        run = run_config["run"]
        seeds = [int(value) for value in (args.seeds or run["seeds"])]
        layer, hook_mode, family = int(run["layer"]), str(run["hook_mode"]), str(args.family)
    else:
        if not args.environment or not args.seeds:
            raise ValueError("calibration requires --environment and --seeds (or --run-config with --family)")
        benchmark = protocol["benchmark"]
        cases = cases_for_phase(
            cases,
            "development",
            frontier_contexts_per_target=int(benchmark["frontier_contexts_per_test_target"]),
        )
        environment = resolve_environment(
            protocol,
            args.environment,
            device=args.device,
            cache_dir=args.cache_dir,
            local_files_only=args.local_files_only,
        )
        experiment = protocol["experiment"]
        seeds = [int(value) for value in args.seeds]
        layer, hook_mode, family = int(experiment["layer"]), str(experiment["hook_mode"]), environment.family
    cases = filter_case_ids(cases, args.case_ids)
    if args.limit:
        cases = cases[: args.limit]
    result = calibrate_benchmark_residual_rms(
        environment,
        cases,
        seeds=seeds,
        layer=layer,
        hook_mode=hook_mode,
        family=family,
        output_path=args.output,
    )
    print(json.dumps(result, sort_keys=True))
    return 0


def _in_memory_scorer(args: argparse.Namespace, protocol: dict[str, Any], cases: list[Any], seeds: list[int]) -> Any:
    from dscope.bench.evaluate import EvalConfig, InMemoryScorer
    from dscope.bench.metrics.preservation import LpipsOutside
    from dscope.bench.metrics.region_score import SiglipScorer

    siglip_config = protocol.get("evaluation", {}).get("siglip", {})
    model = args.siglip_model or str(siglip_config.get("model", "google/siglip2-so400m-patch16-384"))
    revision = args.siglip_revision or siglip_config.get("revision")

    def load_siglip() -> SiglipScorer:
        return SiglipScorer(model, revision=revision, cache_dir=args.cache_dir, local_files_only=args.local_files_only)

    return InMemoryScorer(
        cases=cases,
        seeds=seeds,
        references=args.references_run,
        output=args.run,
        load_siglip=load_siglip,
        load_lpips=LpipsOutside,
        config=EvalConfig.from_dict(_load_config(args.eval_config)),
        score_buffer_size=args.score_buffer_size,
        siglip_batch_size=args.siglip_batch_size,
        lpips_batch_size=args.lpips_batch_size,
    )


def _generate(args: argparse.Namespace) -> int:
    from dscope.bench import generate as runner
    from dscope.bench.cases import cases_for_phase, filter_case_ids
    from dscope.bench.environments import resolve_run_environment
    from dscope.bench.evaluate import score_reference_anchor
    from dscope.bench.runs import SOURCE_IMG, TARGET_IMG
    from dscope.bench.schema import load_cases
    from dscope.models.environment import load_yaml_mapping, resolve_environment
    from dscope.steering.calibration import load_residual_rms

    protocol = load_yaml_mapping(args.protocol)
    if args.reuse_source_reference and args.method not in {"no_intervention", "anchors"}:
        raise ValueError("--reuse-source-reference is valid only for no_intervention and anchors")
    if args.no_images and not args.score:
        raise ValueError("--no-images requires --score")
    image_io = protocol.get("working_image_io", {})
    if not isinstance(image_io, dict):
        raise TypeError("working_image_io must be a mapping")
    png_compress_level = (
        int(args.png_compress_level)
        if args.png_compress_level is not None
        else int(image_io.get("png_compress_level", 6))
    )
    png_writer_threads = (
        int(args.png_writer_threads) if args.png_writer_threads is not None else int(image_io.get("writer_threads", 1))
    )
    run_config = load_yaml_mapping(args.run_config) if args.run_config else None
    if run_config is not None:
        if not args.family:
            raise ValueError("run-config generation requires --family")
        environment = resolve_run_environment(
            protocol,
            run_config,
            args.family,
            device=args.device,
            cache_dir=args.cache_dir,
            local_files_only=args.local_files_only,
            load_vae=True,
        )
    else:
        if not args.environment:
            raise ValueError("generation requires --environment or --run-config with --family")
        environment = resolve_environment(
            protocol,
            args.environment,
            device=args.device,
            cache_dir=args.cache_dir,
            local_files_only=args.local_files_only,
        )
    benchmark = protocol["benchmark"]
    cases = load_cases(_benchmark_path(args.benchmark))
    if run_config is not None:
        if args.phase != "all":
            raise ValueError("a run config uses the full benchmark population; --phase must be all")
    else:
        cases = cases_for_phase(
            cases,
            args.phase,
            frontier_contexts_per_target=int(benchmark["frontier_contexts_per_test_target"]),
        )
    cases = filter_case_ids(cases, args.case_ids)
    if args.limit:
        cases = cases[: args.limit]
    default_seeds = run_config["run"]["seeds"] if run_config is not None else benchmark["seeds"]
    seeds = args.seeds or [int(value) for value in default_seeds]

    rho_values = [float(value) for value in args.rhos] if args.rhos else None
    if rho_values is None and args.rho is not None:
        rho_values = [float(args.rho)]
    strengths_by_unit = _load_strengths_by_unit(args.strengths_by_unit)
    if run_config is not None and rho_values is None:
        rho_values = [float(run_config["intervention"]["rho"])]
    steered = args.method in {"steering_vector", "sae_single_feature"}
    if steered and not args.residual_rms:
        raise ValueError("Oracle Dense and SAE generation require --residual-rms (relative-L2 strength rho * R(t))")
    residual_rms_by_step: list[float] = []
    if args.residual_rms:
        experiment = run_config["run"] if run_config is not None else protocol["experiment"]
        residual_rms_by_step = load_residual_rms(
            args.residual_rms,
            environment=environment,
            layer=int(experiment["layer"]),
            hook_mode=str(experiment["hook_mode"]),
        )
        if rho_values is None and not (args.method == "sae_single_feature" and strengths_by_unit is not None):
            raise ValueError("relative-L2 generation requires --rho or a run config")

    if args.method != "references" and not args.references_run:
        raise ValueError("non-reference generation requires --references-run")
    if args.score and args.method == "references":
        raise ValueError("--score applies to anchors, Oracle Dense and SAE conditions, not to references")
    if args.score and args.method == "no_intervention" and not (run_config is not None or args.reuse_source_reference):
        raise ValueError("--score scores no_intervention only with --reuse-source-reference")
    scorer = _in_memory_scorer(args, protocol, cases, seeds) if args.score else None
    callbacks: dict[str, Any] = {}
    if scorer is not None:
        callbacks = {
            "batch_callback": scorer.score_batch,
            "condition_callback": scorer.finish_condition,
            "skip_condition": scorer.is_complete,
            "write_images": not args.no_images,
        }

    # CLI paths start at the working directory. The run manifest resolves references from its own directory.
    references_root = args.references_run
    if references_root and not Path(references_root).is_absolute():
        references_root = os.path.relpath(references_root, start=args.run)

    result: dict[str, int]
    if args.method == "references":
        result = runner.generate_references(
            protocol,
            environment,
            cases,
            output_root=args.run,
            seeds=seeds,
            png_compress_level=png_compress_level,
            png_writer_threads=png_writer_threads,
        )
    elif args.method == "no_intervention":
        if run_config is not None or args.reuse_source_reference:
            result = runner.register_no_intervention_reference(
                environment,
                output_root=args.run,
                references_root=references_root,
            )
            if scorer is not None:
                score_reference_anchor(scorer, "no_intervention", image_name=SOURCE_IMG)
        else:
            result = runner.generate_no_intervention(
                environment,
                cases,
                output_root=args.run,
                references_root=references_root,
                seeds=seeds,
                png_compress_level=png_compress_level,
                png_writer_threads=png_writer_threads,
            )
    elif args.method == "prompt_rewrite":
        result = runner.register_prompt_rewrite(
            environment,
            output_root=args.run,
            references_root=references_root,
        )
        if scorer is not None:
            score_reference_anchor(scorer, "prompt_rewrite", image_name=TARGET_IMG)
    elif args.method == "anchors":
        # The paper's anchor worker: one scorer for both anchors, so the source crops scored with
        # no_intervention are cached for prompt_rewrite (this fixes the SigLIP batches of both).
        result = {"generated": 0, "skipped": 0}
        for condition, register, image_name in (
            ("no_intervention", runner.register_no_intervention_reference, SOURCE_IMG),
            ("prompt_rewrite", runner.register_prompt_rewrite, TARGET_IMG),
        ):
            counts = register(environment, output_root=args.run, references_root=references_root)
            result = {key: result[key] + counts[key] for key in result}
            if scorer is not None:
                score_reference_anchor(scorer, condition, image_name=image_name)
    elif args.method == "steering_vector":
        if rho_values is None:
            raise ValueError("Oracle Dense generation requires --rho, --rhos or a run config")
        result = runner.generate_dense_conditions(
            protocol,
            environment,
            cases,
            output_root=args.run,
            references_root=references_root,
            seeds=seeds,
            strengths=rho_values,
            residual_rms_by_step=residual_rms_by_step,
            png_compress_level=png_compress_level,
            png_writer_threads=png_writer_threads,
            **callbacks,
        )
    else:
        result = runner.generate_sae_worker(
            protocol,
            environment,
            cases,
            output_root=args.run,
            references_root=references_root,
            seeds=seeds,
            assets=_sae_assets(args),
            strengths=rho_values or [],
            strengths_by_unit=strengths_by_unit,
            cache_dir=args.cache_dir,
            local_files_only=args.local_files_only,
            residual_rms_by_step=residual_rms_by_step,
            png_compress_level=png_compress_level,
            png_writer_threads=png_writer_threads,
            retrieval_strategy=args.retrieval_strategy,
            **callbacks,
        )
    if scorer is not None:
        scorer.close()
    print(json.dumps({"environment": environment.environment_id, "method": args.method, **result}, sort_keys=True))
    return 0


def _sae_assets(args: argparse.Namespace) -> list[dict[str, Any]]:
    from dscope.models.environment import load_yaml_mapping

    if not args.units or not args.unit or not args.sae or not args.feature_index:
        raise ValueError("SAE generation requires --units, --unit, --sae, and --feature-index")
    if not (len(args.unit) == len(args.sae) == len(args.feature_index)):
        raise ValueError("--unit, --sae, and --feature-index must be repeated equally")
    if args.feature_index_sha256 and len(args.feature_index_sha256) != len(args.unit):
        raise ValueError("--feature-index-sha256 must be omitted or repeated once per unit")
    unit_manifest = load_yaml_mapping(args.units)
    assets = []
    for index, (unit_id, checkpoint, feature_index) in enumerate(
        zip(args.unit, args.sae, args.feature_index, strict=True)
    ):
        unit_matches = [value for value in unit_manifest["units"] if value["unit_id"] == unit_id]
        if len(unit_matches) != 1:
            raise ValueError(f"expected exactly one SAE unit {unit_id!r}")
        unit = unit_matches[0]
        index_sha256 = (
            args.feature_index_sha256[index] if args.feature_index_sha256 else unit.get("feature_index_sha256")
        )
        if not index_sha256 or index_sha256 == "required":
            raise ValueError("SAE generation requires a locked --feature-index-sha256")
        assets.append(
            {
                "unit_id": unit_id,
                "checkpoint_path": checkpoint,
                "checkpoint_sha256": str(unit["checkpoint_sha256"]),
                "feature_index_path": feature_index,
                "feature_index_sha256": str(index_sha256),
            }
        )
    return assets


def _masks(args: argparse.Namespace) -> int:
    from PIL import Image
    from tqdm import tqdm

    from dscope.bench.cases import filter_case_ids
    from dscope.bench.metrics.segmentation import Sam3Segmenter, save_mask
    from dscope.bench.runs import (
        MASK_SOURCE,
        MASK_STEERED,
        MASK_TARGET,
        SOURCE_IMG,
        TARGET_IMG,
        cond_dir,
        ref_dir,
        steered_path,
    )
    from dscope.bench.schema import load_cases

    if args.batch_size <= 0:
        raise ValueError("batch_size must be positive")
    cases = filter_case_ids(load_cases(_benchmark_path(args.benchmark)), args.case_ids)
    seg = Sam3Segmenter(
        args.seg_model,
        score_threshold=args.threshold,
        revision=args.seg_revision,
        cache_dir=args.cache_dir,
        local_files_only=args.local_files_only,
    )
    aliases = _load_prompt_aliases(args.prompt_aliases)
    done = skipped = missing = empty = alias_recovered = 0
    times: list[float] = []
    pending = []
    for case in cases:
        for seed in args.seeds:
            if args.conditions:
                requests = [
                    (
                        steered_path(args.run, condition, case.case_id, seed),
                        cond_dir(args.run, condition, case.case_id, seed) / MASK_STEERED,
                    )
                    for condition in args.conditions
                ]
            else:
                directory = ref_dir(args.run, case.case_id, seed)
                requests = [(directory / SOURCE_IMG, directory / MASK_SOURCE)]
                if not args.source_only:
                    requests.append((directory / TARGET_IMG, directory / MASK_TARGET))
            for img_path, out_path in requests:
                if not img_path.exists():
                    missing += 1
                    continue
                if out_path.exists() and not args.overwrite:
                    retry = False
                    if args.retry_empty:
                        with Image.open(out_path) as existing_mask:
                            retry = existing_mask.getbbox() is None
                    if not retry:
                        skipped += 1
                        continue
                pending.append((img_path, out_path, case.region_concept))
    progress = tqdm(total=len(pending), desc="masks", unit="image")
    for start in range(0, len(pending), args.batch_size):
        chunk = pending[start : start + args.batch_size]
        images = [Image.open(image_path).convert("RGB") for image_path, _, _ in chunk]
        try:
            t0 = time.perf_counter()
            concepts = [concept for _, _, concept in chunk]
            fallback_concepts = [aliases.get(concept, ()) for concept in concepts]
            masks, used_concepts = seg.segment_many_with_fallbacks(
                images,
                concepts,
                fallback_concepts,
                batch_size=args.batch_size,
            )
            elapsed = time.perf_counter() - t0
            times.extend([elapsed / len(chunk)] * len(chunk))
            for (_, out_path, concept), mask, used_concept in zip(chunk, masks, used_concepts, strict=True):
                if not mask.any():
                    empty += 1
                elif used_concept != concept:
                    alias_recovered += 1
                out_path.parent.mkdir(parents=True, exist_ok=True)
                save_mask(mask, out_path)
                done += 1
        finally:
            for image in images:
                image.close()
        progress.update(len(chunk))
    progress.close()
    mean_t = sum(times) / len(times) if times else 0.0
    print(
        f"masks: {done} written, {skipped} kept, {missing} missing inputs, "
        f"{alias_recovered} recovered by alias, {empty} empty (invalid region); "
        f"{mean_t:.3f}s/image"
    )
    peak_allocated, peak_reserved = _peak_memory()
    print(
        json.dumps(
            {
                "stage": "segmentation",
                "images": done,
                "alias_recovered": alias_recovered,
                "empty": empty,
                "seconds_per_image": mean_t,
                "peak_memory_allocated_bytes": peak_allocated,
                "peak_memory_reserved_bytes": peak_reserved,
            },
            sort_keys=True,
        )
    )
    return 0


def _evaluate(args: argparse.Namespace) -> int:
    from dscope.bench.cases import filter_case_ids
    from dscope.bench.evaluate import EvalConfig, evaluate_condition
    from dscope.bench.metrics.preservation import LpipsOutside
    from dscope.bench.metrics.region_score import SiglipScorer
    from dscope.bench.schema import load_cases

    if not args.lightweight:
        raise ValueError(
            "only the lightweight evaluation (Region SigLIP Delta and LPIPS-out) is available; pass --lightweight"
        )
    started = time.perf_counter()
    cases = load_cases(_benchmark_path(args.benchmark))
    if args.split != "all":
        cases = [c for c in cases if c.split == args.split]
    cases = filter_case_ids(cases, args.case_ids)
    if args.limit:
        cases = cases[: args.limit]
    cfg = EvalConfig.from_dict(_load_config(args.config))
    siglip = SiglipScorer(
        args.siglip_model,
        revision=args.siglip_revision,
        cache_dir=args.cache_dir,
        local_files_only=args.local_files_only,
    )
    lpips_outside = LpipsOutside()

    # Several conditions share one metric-model load.
    for condition in args.conditions:
        out = (
            args.out
            if args.out and len(args.conditions) == 1
            else str(Path(args.run) / "results" / f"{condition}.jsonl")
        )
        n = evaluate_condition(
            cases,
            args.run,
            condition,
            cfg,
            out,
            args.seeds,
            siglip=siglip,
            lpips_outside=lpips_outside,
            row_batch_size=args.row_batch_size,
            siglip_batch_size=args.siglip_batch_size,
            lpips_batch_size=args.lpips_batch_size,
        )
        print(f"evaluated {n} new rows -> {out}")
    peak_allocated, peak_reserved = _peak_memory()
    print(
        json.dumps(
            {
                "stage": "evaluation",
                "wall_seconds": time.perf_counter() - started,
                "peak_memory_allocated_bytes": peak_allocated,
                "peak_memory_reserved_bytes": peak_reserved,
            },
            sort_keys=True,
        )
    )
    return 0


def _select(args: argparse.Namespace) -> int:
    from dscope.bench.schema import load_cases
    from dscope.bench.selection import select_lightweight_operating_point, select_per_sample_by_group
    from dscope.bench.summary import load_result_rows
    from dscope.train.io import write_jsonl

    cases = load_cases(_benchmark_path(args.benchmark))
    candidates = {
        condition: rows
        for condition, rows in load_result_rows(args.results).items()
        if not args.prefix or condition.startswith(args.prefix)
    }
    if args.per_sample:
        groups = select_per_sample_by_group(candidates, cases=cases, split=args.split or "all")
        for group, rows in groups.items():
            write_jsonl(Path(args.out) / f"{group}.jsonl", rows)
        print(json.dumps({"out": args.out, "rows": {group: len(rows) for group, rows in groups.items()}}))
        return 0
    if not args.lightweight:
        raise ValueError("select needs --per-sample or --lightweight (the Success@P selection is not available)")
    selected = select_lightweight_operating_point(candidates, cases=cases, split=args.split or "dev").to_dict()
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(selected, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(selected, sort_keys=True))
    return 0


def _summarize_seeds(args: argparse.Namespace) -> int:
    from dscope.bench.io import write_csv
    from dscope.bench.schema import load_cases
    from dscope.bench.summary import load_selected_root, per_seed_metrics, percent_of_reference, summarize_over_seeds

    per_seed, coverage = per_seed_metrics(
        load_selected_root(args.selected_root), load_cases(_benchmark_path(args.benchmark))
    )
    summary = percent_of_reference(summarize_over_seeds(per_seed))
    out = Path(args.out)
    write_csv(out / "per_seed_metrics.csv", per_seed)
    write_csv(out / "case_coverage.csv", coverage)
    write_csv(out / "method_summary.csv", summary)
    print(json.dumps({"out": str(out), "per_seed_rows": len(per_seed), "summary_rows": len(summary)}))
    return 0


def _table(args: argparse.Namespace) -> int:
    from dscope.bench.tables import load_layout, read_method_summary, render_latex, render_markdown, steering_main_rows

    layout = load_layout(args.layout)
    rows = steering_main_rows(read_method_summary(args.summary), layout)
    render: Callable[..., str] = render_latex if args.format == "latex" else render_markdown
    text = render(rows, layout)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"table -> {args.out}")
    else:
        print(text, end="")
    return 0
