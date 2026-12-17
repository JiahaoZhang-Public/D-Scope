"""``dscope evaluate``: dictionary-quality evaluation of trained SAEs.

- ``dscope evaluate dictionary``: reconstruction, utilization, dead features and
  semantic coherence of every unit of a multi-SAE training run on one shared
  evaluation stream (``dscope.evaluate.post_training``).
- ``dscope evaluate coherence``: semantic coherence of an existing unique-image
  evidence manifest (``dscope.evaluate.report.run_semantic_coherence``).
- ``dscope evaluate checkpoint``: print a checkpoint's metadata and trainer state.
"""

from __future__ import annotations

import argparse
import json

from dscope.cli._common import add_group, add_strict_command
from dscope.evaluate.post_training import run_post_training_evaluation
from dscope.evaluate.report import run_semantic_coherence
from dscope.sae.checkpoint import load_checkpoint, resolve_checkpoint_path


def register(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Add the ``evaluate`` group and its commands."""
    commands = add_group(subparsers, "evaluate", help_text="Evaluate trained SAE dictionaries.")

    dictionary = add_strict_command(
        commands,
        "dictionary",
        help_text="Evaluate a complete multi-SAE training run on one shared evaluation stream.",
        handler=_dictionary,
    )
    dictionary.add_argument("--config", required=True, help="Post-training evaluation YAML.")
    dictionary.add_argument("--training-run", required=True, help="Completed multi-SAE training run directory.")
    dictionary.add_argument("--output-dir", required=True)
    dictionary.add_argument("--prompt-path", help="Optional portable override for the prompt JSONL.")

    coherence = add_strict_command(
        commands,
        "coherence",
        help_text="Evaluate SAE feature coherence from a unique-image top-patch manifest.",
        handler=_coherence,
    )
    coherence.add_argument("--config", required=True)
    coherence.add_argument("--manifest", required=True)
    coherence.add_argument("--artifact-root", required=True)
    coherence.add_argument("--output-dir", required=True)

    checkpoint = add_strict_command(
        commands,
        "checkpoint",
        help_text="Print an SAE checkpoint's metadata and trainer state.",
        handler=_checkpoint,
    )
    checkpoint.add_argument(
        "--sae",
        required=True,
        help="Checkpoint path or directory containing checkpoints/sae_checkpoint.pt.",
    )


def _dictionary(args: argparse.Namespace) -> int:
    summary = run_post_training_evaluation(
        args.config,
        training_run=args.training_run,
        output_dir=args.output_dir,
        prompt_path=args.prompt_path,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def _coherence(args: argparse.Namespace) -> int:
    summary = run_semantic_coherence(
        args.config,
        manifest_path=args.manifest,
        artifact_root=args.artifact_root,
        output_dir=args.output_dir,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def _checkpoint(args: argparse.Namespace) -> int:
    bundle = load_checkpoint(resolve_checkpoint_path(args.sae))
    print({"metadata": bundle.metadata, "trainer_state": bundle.trainer_state})
    return 0
