"""``dscope train``: SAE training commands.

- ``dscope train run``: one SAE from a single-activation config
  (``dscope.train.single``).
- ``dscope train multi``: several SAE units from one shared activation pipeline
  (``dscope.train.multi``).
- ``dscope train expand-units``: the paper's 150 formal units and one
  ``dscope train multi`` config per training job, from a dictionary protocol
  (``dscope.train.units``).
- ``dscope train sparsity-search grid | grid-select | trials | select | propose``:
  the decision steps of the matched-sparsity search
  (``dscope.train.sparsity_search``). They read and write JSON; trial tables
  may also be ``.jsonl`` or ``.csv``.

Arguments not recognized by ``run`` and ``multi`` are dotted config overrides,
for example ``--train.lr 3e-4`` or ``--runtime.device=cpu``; the other commands
reject unknown arguments with exit code 2, like every strict ``dscope`` command.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from dscope.cli._common import add_command, add_group, add_strict_command, load_config_with_overrides
from dscope.config import load_config
from dscope.train import sparsity_search as search
from dscope.train.config import resolve_multi_sae_plan
from dscope.train.io import read_records
from dscope.train.multi import run_multi_training
from dscope.train.single import run_training
from dscope.train.units import expand_protocol, write_expanded_protocol

PROPOSAL_STAGES = (
    "layer14-round1",
    "layer14-round",
    "layer14-target-grid",
    "remaining-initial",
    "remaining-target-grid",
)


def register(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Add the ``train`` group and its commands."""
    commands = add_group(subparsers, "train", help_text="Train sparse autoencoders on DiT activations.")

    run = add_command(commands, "run", help_text="Train one SAE run.", handler=_run)
    run.add_argument("--config", required=True, help="Path to experiment YAML config.")
    run.add_argument("--output-dir", help="Override run output directory.")
    run.add_argument(
        "--resume-from",
        help="Resume trainer state from a checkpoint path. train.steps is the total target step.",
    )
    run.add_argument(
        "--dry-run",
        action="store_true",
        help="Load config and print planned run without training.",
    )

    multi = add_command(
        commands,
        "multi",
        help_text="Train multiple SAE units from one shared visual-DiT activation pipeline.",
        handler=_multi,
    )
    multi.add_argument("--config", required=True)
    multi.add_argument("--output-dir")
    multi.add_argument("--dry-run", action="store_true")

    expand = add_strict_command(
        commands,
        "expand-units",
        help_text="Write one `dscope train multi` config per training job of a dictionary protocol.",
        handler=_expand_units,
    )
    expand.add_argument("--protocol", required=True, help="Dictionary protocol YAML.")
    expand.add_argument("--out", required=True, help="Empty or new output directory.")
    expand.add_argument("--prompt-path", help="Prompt JSONL for data.prompt_path (default: the protocol's).")
    expand.add_argument(
        "--output-root",
        default="runs/dictionaries",
        help="Parent directory of each job's runtime.output_dir.",
    )

    _register_sparsity_search(commands)


def _register_sparsity_search(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    steps = add_group(commands, "sparsity-search", help_text="Decision steps of the matched-sparsity search.")

    grid = add_strict_command(steps, "grid", help_text="Expand the 500-trial coefficient grid.", handler=_grid)
    grid.add_argument("--protocol", required=True, help="Protocol YAML with parameter_tuning.coefficient_grids.")
    _add_out(grid)

    grid_select = add_strict_command(
        steps,
        "grid-select",
        help_text="Reduce the 500 grid trials to 100 cell selections.",
        handler=_grid_select,
    )
    _add_units_and_summaries(grid_select)
    _add_out(grid_select)

    trials = add_strict_command(
        steps,
        "trials",
        help_text="Turn proposed units and their final validation summaries into a trial table.",
        handler=_trials,
    )
    _add_units_and_summaries(trials)
    _add_out(trials)

    select = add_strict_command(
        steps,
        "select",
        help_text="Select the minimum-MSE trial inside the L0 target for every tuned cell on --layers.",
        handler=_select,
    )
    _add_trial_inputs(select)
    select.add_argument("--layers", type=int, nargs="+", required=True)
    _add_out(select)

    propose = add_strict_command(
        steps,
        "propose",
        help_text="Propose the next round of candidates for the still-unmatched cells.",
        handler=_propose,
    )
    propose.add_argument("--stage", choices=PROPOSAL_STAGES, required=True)
    _add_trial_inputs(propose)
    propose.add_argument("--reference", nargs="+", default=[], help="Layer-14 trial tables (remaining-initial).")
    propose.add_argument("--round", type=int, dest="round_number", help="Round number (>= 2) of the proposal.")
    propose.add_argument("--layers", type=int, nargs="+", help="Layers of the remaining-layer stages.")
    propose.add_argument("--targets", type=float, nargs="+", help="Validation L0 targets of target-grid stages.")
    _add_out(propose)


def _add_out(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--out", help="Output JSON path (default: standard output).")


def _add_units_and_summaries(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--units", required=True, help="JSON list of trial units (or a mapping with `units`).")
    parser.add_argument(
        "--summaries",
        required=True,
        help="JSON mapping of unit ID to its final validation summary.",
    )


def _add_trial_inputs(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--trials", nargs="+", default=[], help="Trial tables (SparsityTrial records).")
    parser.add_argument("--baseline", help="Coefficient-grid result (`grid-select` output) or its candidate rows.")
    parser.add_argument(
        "--default-layer",
        type=int,
        help="Layer of trial rows that record none (default: 14 for the layer-14 stages).",
    )


def _run(args: argparse.Namespace, overrides: list[str]) -> int:
    config = load_config_with_overrides(args.config, overrides)
    if args.resume_from:
        config.setdefault("checkpoint", {})["resume_from"] = args.resume_from
    if args.dry_run:
        print(config)
        return 0
    final_metrics = run_training(config, output_dir=args.output_dir)
    print(final_metrics)
    return 0


def _multi(args: argparse.Namespace, overrides: list[str]) -> int:
    config = load_config_with_overrides(args.config, overrides)
    plan = resolve_multi_sae_plan(config)
    if args.dry_run:
        print(json.dumps(plan.as_dict(), indent=2, sort_keys=True))
        return 0
    summary = run_multi_training(config, output_dir=args.output_dir)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def _expand_units(args: argparse.Namespace) -> int:
    expanded = expand_protocol(args.protocol, prompt_path=args.prompt_path, output_root=args.output_root)
    written = write_expanded_protocol(expanded, args.out)
    for path in written:
        print(path)
    return 0


def _emit(value: Any, out: str | None) -> None:
    text = json.dumps(value, indent=2) + "\n"
    if out is None:
        sys.stdout.write(text)
        return
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _units_and_summaries(args: argparse.Namespace) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    units = read_records(args.units, keys=("units",))
    summaries = json.loads(Path(args.summaries).read_text(encoding="utf-8"))
    if not isinstance(summaries, dict):
        raise SystemExit("--summaries must be a JSON mapping of unit ID to summary")
    return units, summaries


def _grid(args: argparse.Namespace) -> int:
    protocol = load_config(args.protocol)
    _emit(search.build_tuning_units(protocol["parameter_tuning"]["coefficient_grids"]), args.out)
    return 0


def _grid_select(args: argparse.Namespace) -> int:
    units, summaries = _units_and_summaries(args)
    _emit(search.aggregate_tuning_results(units, summaries), args.out)
    return 0


def _trials(args: argparse.Namespace) -> int:
    units, summaries = _units_and_summaries(args)
    missing = sorted(str(unit["id"]) for unit in units if str(unit["id"]) not in summaries)
    if missing:
        raise SystemExit(f"--summaries has no entry for {len(missing)} units, e.g. {missing[0]}")
    _emit([search.trial_from_summary(unit, summaries[str(unit["id"])]).as_dict() for unit in units], args.out)
    return 0


def _load_trials(
    args: argparse.Namespace,
    *,
    layers: tuple[int, ...],
    default_layer: int | None,
) -> list[search.SparsityTrial]:
    trials: list[search.SparsityTrial] = []
    if args.baseline:
        rows = read_records(args.baseline, keys=("candidates",))
        trials.extend(search.baseline_trials(rows, layers=layers))
    layer = args.default_layer if args.default_layer is not None else default_layer
    for path in args.trials:
        trials.extend(search.trials_from_rows(read_records(path, keys=("trials",)), default_layer=layer))
    return trials


def _select(args: argparse.Namespace) -> int:
    layers = tuple(args.layers)
    trials = _load_trials(args, layers=layers, default_layer=None)
    _emit(search.select_cells(trials, layers=layers), args.out)
    return 0


def _require_round(args: argparse.Namespace) -> int:
    if args.round_number is None:
        raise SystemExit(f"--stage {args.stage} requires --round")
    return int(args.round_number)


def _propose(args: argparse.Namespace) -> int:
    stage = str(args.stage)
    units: list[dict[str, Any]]
    if stage == "layer14-round1":
        units = search.build_layer14_round1_units()
    elif stage.startswith("layer14-"):
        layer14 = (search.REFERENCE_LAYER,)
        trials = _load_trials(args, layers=layer14, default_layer=search.REFERENCE_LAYER)
        round_number = _require_round(args)
        if stage == "layer14-round":
            units = search.propose_layer14_round_units(trials, round_number=round_number)
        else:
            targets = tuple(args.targets) if args.targets else search.LAYER14_TARGET_GRID
            units = search.propose_layer14_target_grid_units(
                trials, round_number=round_number, target_l0_values=targets
            )
    else:
        layers = tuple(args.layers) if args.layers else search.REMAINING_LAYERS
        targets = tuple(args.targets) if args.targets else search.REMAINING_TARGET_GRID
        trials = _load_trials(args, layers=layers, default_layer=None)
        if stage == "remaining-initial":
            reference: list[search.SparsityTrial] = []
            for path in args.reference:
                rows = read_records(path, keys=("trials",))
                reference.extend(search.trials_from_rows(rows, default_layer=search.REFERENCE_LAYER))
            units = search.propose_remaining_initial_units(trials, reference, layers=layers, target_l0_values=targets)
        else:
            units = search.propose_remaining_target_grid_units(
                trials, round_number=_require_round(args), layers=layers, target_l0_values=targets
            )
    _emit(units, args.out)
    return 0
