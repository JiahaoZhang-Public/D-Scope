"""``dscope readout``: single-feature concept readout from frozen SAE activations (paper App. G).

Commands follow the protocol order:

- ``select-text``: freeze the text-selected feature before any image is inspected
- ``pool``: top-K pooled SAE scores for every image from saved hidden states
- ``image-baseline``: final-image SigLIP text-contrast scores
- ``select-discovery``: freeze the discovery feature from human discovery labels
- ``evaluate``: held-out AUROC with scene-clustered bootstrap intervals
- ``k-sensitivity``: per-K discovery reselection and paired scene bootstrap

Every command takes the protocol config (``--config``, for example
``configs/paper/nudity_readout/readout.yaml``) and an ``--output`` path; the
logic is in ``dscope.applications.readout.run``. Results are printed as JSON.
"""

from __future__ import annotations

import argparse
import json

from dscope.applications.readout.run import (
    run_evaluate,
    run_image_baseline,
    run_k_sensitivity,
    run_pool,
    run_select_discovery,
    run_select_text,
)
from dscope.cli._common import add_group, add_strict_command

__all__ = ["register"]


def register(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Add the ``readout`` group and its commands."""
    commands = add_group(subparsers, "readout", help_text="Single-feature concept readout from frozen SAE activations.")

    text = add_strict_command(
        commands,
        "select-text",
        help_text="Freeze the text-selected feature from the visual index.",
        handler=_select_text,
    )
    text.add_argument("--catalog", required=True, help="Feature-index manifest.json of the configured unit.")
    text.add_argument("--device", default="cpu")

    pool = add_strict_command(
        commands,
        "pool",
        help_text="Top-K pooled SAE scores from saved hidden states.",
        handler=_pool,
    )
    pool.add_argument("--index", required=True)
    pool.add_argument("--checkpoint", required=True)
    pool.add_argument("--ks", type=int, nargs="+", default=None)
    pool.add_argument("--threads", type=int, default=None)

    image = add_strict_command(
        commands,
        "image-baseline",
        help_text="Final-image SigLIP text-contrast scores.",
        handler=_image_baseline,
    )
    image.add_argument("--index", required=True)
    image.add_argument("--device", default="cpu")

    discovery = add_strict_command(
        commands,
        "select-discovery",
        help_text="Freeze the discovery-selected feature.",
        handler=_select_discovery,
    )
    discovery.add_argument("--index", required=True)
    discovery.add_argument("--labels", required=True)
    discovery.add_argument("--scores", required=True)
    discovery.add_argument("--k", type=int, default=None)

    evaluate = add_strict_command(
        commands,
        "evaluate",
        help_text="Held-out AUROC with scene-clustered bootstrap intervals.",
        handler=_evaluate,
    )
    evaluate.add_argument("--index", required=True)
    evaluate.add_argument("--scores", required=True)
    evaluate.add_argument("--k", type=int, default=None)
    evaluate.add_argument("--labels", default=None)
    evaluate.add_argument("--text-selection", default=None)
    evaluate.add_argument("--discovery-selection", default=None)
    evaluate.add_argument("--image-scores", default=None)

    sensitivity = add_strict_command(
        commands,
        "k-sensitivity",
        help_text="Per-K discovery reselection and paired scene bootstrap.",
        handler=_k_sensitivity,
    )
    sensitivity.add_argument("--index", required=True)
    sensitivity.add_argument("--labels", required=True)
    sensitivity.add_argument("--scores", required=True)
    sensitivity.add_argument("--discovery-selection", required=True)

    for parser in (text, image):
        parser.add_argument("--cache-dir", default=None)
        parser.add_argument("--local-files-only", action="store_true")
    for parser in (text, pool, image, discovery, evaluate, sensitivity):
        parser.add_argument("--config", required=True)
        parser.add_argument("--output", required=True)


def _select_text(args: argparse.Namespace) -> int:
    result = run_select_text(
        config_path=args.config,
        catalog=args.catalog,
        output=args.output,
        device=args.device,
        cache_dir=args.cache_dir,
        local_files_only=args.local_files_only,
    )
    print(json.dumps(result), flush=True)
    return 0


def _report_progress(done: int, total: int) -> None:
    if done % 20 == 0 or done == total:
        print(f"pooled {done}/{total}", flush=True)


def _pool(args: argparse.Namespace) -> int:
    result = run_pool(
        config_path=args.config,
        index=args.index,
        checkpoint=args.checkpoint,
        output=args.output,
        ks=args.ks,
        threads=args.threads,
        progress=_report_progress,
    )
    print(json.dumps(result))
    return 0


def _image_baseline(args: argparse.Namespace) -> int:
    result = run_image_baseline(
        config_path=args.config,
        index=args.index,
        output=args.output,
        device=args.device,
        cache_dir=args.cache_dir,
        local_files_only=args.local_files_only,
    )
    print(json.dumps(result))
    return 0


def _select_discovery(args: argparse.Namespace) -> int:
    result = run_select_discovery(
        config_path=args.config,
        index=args.index,
        labels=args.labels,
        scores=args.scores,
        output=args.output,
        k=args.k,
    )
    print(json.dumps(result), flush=True)
    return 0


def _evaluate(args: argparse.Namespace) -> int:
    result = run_evaluate(
        config_path=args.config,
        index=args.index,
        scores=args.scores,
        output=args.output,
        k=args.k,
        labels=args.labels,
        text_selection=args.text_selection,
        discovery_selection=args.discovery_selection,
        image_scores=args.image_scores,
    )
    print(json.dumps(result), flush=True)
    return 0


def _k_sensitivity(args: argparse.Namespace) -> int:
    tables = run_k_sensitivity(
        config_path=args.config,
        index=args.index,
        labels=args.labels,
        scores=args.scores,
        discovery_selection=args.discovery_selection,
        output=args.output,
    )
    print(json.dumps(tables["summary"], indent=2), flush=True)
    return 0
