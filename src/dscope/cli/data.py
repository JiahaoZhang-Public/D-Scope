"""``dscope data``: prompt-corpus preparation.

- ``dscope data prepare-prompts``: materialize a prompt-only JSONL
  (``{"id", "prompt"}`` rows) and its provenance manifest from a Hugging Face
  dataset (``dscope.data.laion_coco.prepare_from_huggingface``).

The paper's 500,000-prompt corpus is released as
``jiahaozhang2003/D-Scope-TrainingPrompts-ReLAION-COCO``; its record is
``prompt_dataset`` in ``configs/paper/dictionaries/protocol.yaml``.
"""

from __future__ import annotations

import argparse

from dscope.cli._common import add_group, add_strict_command
from dscope.data.laion_coco import prepare_from_huggingface

__all__ = ["register"]


def register(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Add the ``data`` group and its commands."""
    commands = add_group(subparsers, "data", help_text="Prepare the prompt corpus.")
    prepare = add_strict_command(
        commands,
        "prepare-prompts",
        help_text="Write a prompt-only JSONL and its provenance manifest from a Hugging Face dataset.",
        handler=_prepare_prompts,
    )
    prepare.add_argument("--dataset", default="laion/relaion-coco")
    prepare.add_argument("--revision", help="Immutable Hugging Face dataset commit SHA.")
    prepare.add_argument("--split", default="train")
    prepare.add_argument("--output", default="data/laion_coco_prompts.jsonl")
    prepare.add_argument("--manifest", help="Output provenance JSON. Defaults beside the prompt JSONL.")
    prepare.add_argument(
        "--prompt-column",
        help="Caption/prompt column. Defaults to TEXT/caption/text/prompt probing.",
    )
    prepare.add_argument("--limit", type=int, help="Optional row limit for smoke tests or small pilot runs.")
    prepare.add_argument(
        "--columns",
        nargs="*",
        help="Optional dataset columns to project before reading parquet shards.",
    )
    prepare.add_argument("--token", help="Hugging Face token. Omit to use cached login.")
    prepare.add_argument("--streaming", action=argparse.BooleanOptionalAction, default=True)


def _prepare_prompts(args: argparse.Namespace) -> int:
    count = prepare_from_huggingface(
        output=args.output,
        dataset=args.dataset,
        revision=args.revision,
        split=args.split,
        streaming=bool(args.streaming),
        token=args.token,
        columns=args.columns,
        prompt_column=args.prompt_column,
        limit=args.limit,
        manifest=args.manifest,
    )
    print(f"wrote {count} prompts to {args.output}")
    return 0
