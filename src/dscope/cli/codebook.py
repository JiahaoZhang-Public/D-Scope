"""Export an SAE decoder codebook and find features by decoder cosine similarity."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from dscope.cli._common import add_group, add_strict_command
from dscope.sae.checkpoint import load_checkpoint, resolve_checkpoint_path


def register(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    group = add_group(subparsers, "codebook", help_text="Export and search decoder directions.")
    export = add_strict_command(group, "export", help_text="Save one row per SAE feature.", handler=_export)
    export.add_argument("--sae", required=True, help="Run directory, checkpoint or hf:// URI.")
    export.add_argument("--out", type=Path, required=True)
    nearest = add_strict_command(group, "neighbors", help_text="Find similar decoder features.", handler=_neighbors)
    nearest.add_argument("--codebook", type=Path, required=True)
    nearest.add_argument("--feature", type=int, required=True)
    nearest.add_argument("--top-k", type=int, default=5)


def _export(args: argparse.Namespace) -> int:
    checkpoint = resolve_checkpoint_path(args.sae)
    if args.out.resolve() == checkpoint.resolve():
        raise SystemExit("Choose a different output path from the checkpoint.")
    sae = load_checkpoint(checkpoint).sae
    directions = sae.decoder_directions().detach().cpu().contiguous()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_file({"decoder": directions}, str(args.out))
    print(f"Saved {len(directions)} features of dimension {directions.shape[1]} to {args.out}")
    return 0


def _neighbors(args: argparse.Namespace) -> int:
    directions = load_file(str(args.codebook))["decoder"].float()
    if not 0 <= args.feature < len(directions) or args.top_k < 1:
        raise SystemExit(f"Expected a feature in [0, {len(directions)}) and a positive --top-k.")
    unit = torch.nn.functional.normalize(directions, dim=1)
    scores = unit @ unit[args.feature]
    scores[args.feature] = -torch.inf
    ids = scores.argsort(descending=True, stable=True)[: min(args.top_k, len(scores) - 1)]
    print(json.dumps([{"feature_id": i, "cosine": float(scores[i])} for i in ids.tolist()], indent=2))
    return 0
