"""``dscope suppress``: single-feature style suppression and its style classifiers (paper App. F).

- ``dscope suppress plan``: prompt and image counts of a suppression config.
- ``dscope suppress generate --stage baseline | interventions | all``:
  baseline images, anchor statistics, per-SAE feature rules and targeted /
  mismatched intervention images (``dscope.applications.suppression.runner``).
- ``dscope suppress evaluate --stage baseline | full``: the baseline gate, or
  UA / IRA / CRA of every SAE, target style and condition.
- ``dscope suppress aggregate``: the paper's per-style, per-SAE and
  configuration tables from the evaluation outputs
  (``dscope.applications.suppression.aggregate``).
- ``dscope suppress fetch-prompts``: download and verify the UnlearnCanvas
  anchor prompts (``dscope.applications.suppression.resources``).
- ``dscope suppress classifier plan | generate | prepare | train | evaluate``:
  the generator-specific style classifiers
  (``dscope.applications.suppression.classifier``).

``--resource-root`` is optional everywhere: without it, the anchor prompts
come from ``$DSCOPE_UNLEARNCANVAS_RESOURCES`` or the user cache, downloaded at
the pinned SAeUron revision on first use.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from dscope.applications.suppression import aggregate, classifier, load_config, runner
from dscope.applications.suppression.resources import ensure_unlearncanvas_resources
from dscope.cli._common import add_command, add_group

__all__ = ["register"]

SUPPRESSION_MODELS = ("all", "sana", "nitro")
CLASSIFIER_MODELS = ("sana", "nitro")
WANDB_MODES = ("online", "offline", "disabled", "shared")


def register(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Add the ``suppress`` group and its commands."""
    commands = add_group(
        subparsers,
        "suppress",
        help_text="Single-feature style suppression with SAE dictionaries and its style classifiers.",
    )

    plan = add_command(commands, "plan", help_text="Print the prompt and image counts of a config.", handler=_plan)
    plan.add_argument("--config", required=True, help="Style-suppression config YAML.")
    plan.add_argument("--units", required=True, help="30-unit layer-14 SAE manifest YAML.")

    generate = add_command(
        commands,
        "generate",
        help_text="Generate baseline and/or intervention images.",
        handler=_generate,
    )
    generate.add_argument("--config", required=True)
    generate.add_argument("--units", required=True)
    generate.add_argument(
        "--checkpoints-root",
        required=True,
        help="Directory with <family>/units/<unit_id>/checkpoints/best.pt for every unit.",
    )
    _add_resource_root(generate)
    generate.add_argument("--output", required=True, help="Run directory for images, anchors and selections.")
    generate.add_argument("--model", choices=SUPPRESSION_MODELS, default="all")
    generate.add_argument("--stage", choices=("baseline", "interventions", "all"), required=True)
    generate.add_argument("--device", default="cuda")
    generate.add_argument("--cache-dir", help="Hugging Face cache directory for the generators.")
    generate.add_argument("--local-files-only", action="store_true")
    generate.add_argument("--limit-units", type=int)
    generate.add_argument("--unit-ids", nargs="*")
    generate.add_argument("--target-styles", nargs="*")
    generate.add_argument(
        "--smoke",
        action="store_true",
        help="One target style, one styled and one plain prompt, one seed.",
    )

    evaluate = add_command(
        commands,
        "evaluate",
        help_text="Score generated images: the baseline gate, or UA / IRA / CRA of every intervention.",
        handler=_evaluate,
    )
    evaluate.add_argument("--stage", choices=("baseline", "full"), required=True)
    evaluate.add_argument("--config", required=True)
    evaluate.add_argument("--units", help="30-unit manifest; required for --stage full.")
    evaluate.add_argument("--output", required=True, help="Run directory written by `generate`.")
    evaluate.add_argument("--metrics-output", help="Metrics directory (default: <output>/metrics).")
    evaluate.add_argument("--style-classifier", required=True, help="Generator-specific style classifier checkpoint.")
    evaluate.add_argument("--object-classifier", required=True, help="UnlearnCanvas object classifier checkpoint.")
    evaluate.add_argument("--model", choices=SUPPRESSION_MODELS, default="all")
    evaluate.add_argument("--device", default="cuda")
    evaluate.add_argument("--batch-size", type=int, default=32)
    evaluate.add_argument("--unit-ids", nargs="*")
    evaluate.add_argument("--target-styles", nargs="*")

    summarize = add_command(
        commands,
        "aggregate",
        help_text="Build the per-style, per-SAE and configuration tables from evaluation outputs.",
        handler=_aggregate,
    )
    summarize.add_argument("--summary", nargs="+", required=True, help="summary.csv files of all shards.")
    summarize.add_argument(
        "--predictions",
        nargs="*",
        default=[],
        help="predictions.csv files of all shards; adds the bootstrap intervals.",
    )
    summarize.add_argument(
        "--baseline-gate",
        action="append",
        required=True,
        metavar="MODEL=PATH",
        help="baseline_gate.json of one model (repeat for each model).",
    )
    summarize.add_argument("--output", required=True, help="Output directory.")

    fetch = add_command(
        commands,
        "fetch-prompts",
        help_text="Download (or verify) the UnlearnCanvas anchor prompts and print their resource root.",
        handler=_fetch_prompts,
    )
    _add_resource_root(fetch)

    _register_classifier(commands)


def _register_classifier(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    steps = add_group(commands, "classifier", help_text="Generator-specific 51-way UnlearnCanvas style classifiers.")

    plan = add_command(steps, "plan", help_text="Print the dataset counts.", handler=_classifier_plan)
    plan.add_argument("--config", required=True, help="Style-classifier config YAML.")
    _add_resource_root(plan)

    generate = add_command(steps, "generate", help_text="Generate the dataset images.", handler=_classifier_generate)
    generate.add_argument("--config", required=True)
    _add_resource_root(generate)
    generate.add_argument("--output", required=True)
    generate.add_argument("--model", choices=CLASSIFIER_MODELS, required=True)
    generate.add_argument("--split", choices=("all", "train", "validation"), default="all")
    generate.add_argument("--device", default="cuda")
    generate.add_argument("--cache-dir")
    generate.add_argument("--local-files-only", action="store_true")
    generate.add_argument("--batch-size", type=int)
    generate.add_argument("--limit", type=int)

    prepare = add_command(
        steps,
        "prepare",
        help_text="Check the images and write the sample index and split metadata.",
        handler=_classifier_prepare,
    )
    prepare.add_argument("--config", required=True)
    _add_resource_root(prepare)
    prepare.add_argument("--output", required=True)
    prepare.add_argument("--model", choices=CLASSIFIER_MODELS, required=True)
    prepare.add_argument("--verify-images", action="store_true")

    train = add_command(steps, "train", help_text="Fine-tune the classifier.", handler=_classifier_train)
    train.add_argument("--config", required=True)
    train.add_argument("--output", required=True)
    train.add_argument("--model", choices=CLASSIFIER_MODELS, required=True)
    train.add_argument("--device", default="cuda")
    train.add_argument(
        "--hf-dataset-dir",
        help="Local copy of the Parquet dataset export (data/{train,validation}-*.parquet).",
    )
    train.add_argument("--wandb-mode", choices=WANDB_MODES)
    train.add_argument("--save-epochs", nargs="*", type=int, default=[])

    evaluate = add_command(
        steps,
        "evaluate",
        help_text="Score an image index with a classifier checkpoint.",
        handler=_classifier_evaluate,
    )
    evaluate.add_argument("--config", required=True)
    evaluate.add_argument("--checkpoint", required=True)
    evaluate.add_argument(
        "--input-index",
        required=True,
        help="CSV with path, kind and expected_style columns (e.g. baseline_predictions.csv).",
    )
    evaluate.add_argument("--output", required=True)
    evaluate.add_argument("--model", choices=CLASSIFIER_MODELS, required=True)
    evaluate.add_argument("--device", default="cuda")


def _add_resource_root(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--resource-root",
        help=(
            "UnlearnCanvas_resources directory of a SAeUron checkout at the pinned revision "
            "(default: $DSCOPE_UNLEARNCANVAS_RESOURCES, else the user cache, downloading on first use)."
        ),
    )


def _reject_overrides(overrides: list[str]) -> None:
    if overrides:
        raise SystemExit(f"dscope suppress: unrecognized arguments: {' '.join(overrides)}")


def _plan(args: argparse.Namespace, overrides: list[str]) -> int:
    _reject_overrides(overrides)
    counts = runner.campaign_counts(load_config(args.config), runner.load_units(args.units))
    print(json.dumps(counts, indent=2, sort_keys=True))
    return 0


def _generate(args: argparse.Namespace, overrides: list[str]) -> int:
    _reject_overrides(overrides)
    return runner.run_generation(
        load_config(args.config),
        runner.load_units(args.units),
        checkpoints_root=args.checkpoints_root,
        output=args.output,
        stage=args.stage,
        resource_root=args.resource_root,
        model=args.model,
        device=args.device,
        cache_dir=args.cache_dir,
        local_files_only=bool(args.local_files_only),
        limit_units=args.limit_units,
        unit_ids=args.unit_ids,
        requested_target_styles=args.target_styles,
        smoke=bool(args.smoke),
    )


def _evaluate(args: argparse.Namespace, overrides: list[str]) -> int:
    _reject_overrides(overrides)
    config = load_config(args.config)
    if args.stage == "baseline":
        return runner.evaluate_baseline(
            config,
            output=args.output,
            style_classifier=args.style_classifier,
            object_classifier=args.object_classifier,
            metrics_output=args.metrics_output,
            model=args.model,
            device=args.device,
            batch_size=args.batch_size,
            requested_target_styles=args.target_styles,
        )
    if not args.units:
        raise SystemExit("dscope suppress evaluate --stage full requires --units")
    return runner.evaluate_full(
        config,
        runner.load_units(args.units),
        output=args.output,
        style_classifier=args.style_classifier,
        object_classifier=args.object_classifier,
        metrics_output=args.metrics_output,
        model=args.model,
        device=args.device,
        batch_size=args.batch_size,
        unit_ids=args.unit_ids,
        requested_target_styles=args.target_styles,
    )


def _gate_paths(values: list[str]) -> dict[str, str]:
    gates: dict[str, str] = {}
    for value in values:
        model, separator, path = value.partition("=")
        if not separator or not model or not path:
            raise SystemExit(f"--baseline-gate expects MODEL=PATH, got {value!r}")
        gates[model] = path
    return gates


def _aggregate(args: argparse.Namespace, overrides: list[str]) -> int:
    _reject_overrides(overrides)
    payload = aggregate.aggregate_run(
        args.summary,
        _gate_paths(args.baseline_gate),
        output=args.output,
        prediction_paths=args.predictions,
    )
    counts = {key: payload[key] for key in ("prediction_rows", "style_condition_rows", "sae_rows", "selected")}
    print(json.dumps(counts, indent=2, sort_keys=True))
    return 0


def _fetch_prompts(args: argparse.Namespace, overrides: list[str]) -> int:
    _reject_overrides(overrides)
    print(ensure_unlearncanvas_resources(args.resource_root))
    return 0


def _resources(args: argparse.Namespace) -> Path:
    return ensure_unlearncanvas_resources(args.resource_root)


def _classifier_plan(args: argparse.Namespace, overrides: list[str]) -> int:
    _reject_overrides(overrides)
    counts = classifier.dataset_counts(load_config(args.config), _resources(args))
    print(json.dumps(counts, indent=2, sort_keys=True))
    return 0


def _classifier_generate(args: argparse.Namespace, overrides: list[str]) -> int:
    _reject_overrides(overrides)
    return classifier.generate_dataset(
        load_config(args.config),
        _resources(args),
        model=args.model,
        output=args.output,
        split=args.split,
        device=args.device,
        cache_dir=args.cache_dir,
        local_files_only=bool(args.local_files_only),
        batch_size=args.batch_size,
        limit=args.limit,
    )


def _classifier_prepare(args: argparse.Namespace, overrides: list[str]) -> int:
    _reject_overrides(overrides)
    return classifier.prepare_dataset(
        load_config(args.config),
        _resources(args),
        model=args.model,
        output=args.output,
        verify_images=bool(args.verify_images),
    )


def _classifier_train(args: argparse.Namespace, overrides: list[str]) -> int:
    _reject_overrides(overrides)
    return classifier.train_classifier(
        load_config(args.config),
        model=args.model,
        output=args.output,
        device=args.device,
        hf_dataset_dir=args.hf_dataset_dir,
        wandb_mode=args.wandb_mode,
        save_epochs=args.save_epochs,
    )


def _classifier_evaluate(args: argparse.Namespace, overrides: list[str]) -> int:
    _reject_overrides(overrides)
    return classifier.evaluate_checkpoint(
        load_config(args.config),
        checkpoint=args.checkpoint,
        input_index=args.input_index,
        output=args.output,
        model=args.model,
        device=args.device,
    )
