"""``dscope index build``: build a checkpoint-bound SigLIP 2 visual-centroid feature index (paper Sec. 3.2).

Reads a shared activation cache (``dscope evidence cache``) and writes
``index.safetensors``, ``manifest.json`` and ``COMPLETE.json``
(``dscope.index.build``). The manifest is printed as YAML.
"""

from __future__ import annotations

import argparse

import yaml

from dscope.cli._common import add_group, add_strict_command
from dscope.cli.evidence import add_encoder_arguments, encoder_mapping
from dscope.index.build import build_feature_index


def register(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Add the ``index`` group and its commands."""
    commands = add_group(subparsers, "index", help_text="Build visual feature indexes.")

    build = add_strict_command(
        commands,
        "build",
        help_text="Build one immutable SigLIP visual-centroid index from a shared activation cache.",
        handler=_build,
    )
    build.add_argument("--cache-manifest", required=True)
    build.add_argument("--unit-id", required=True)
    build.add_argument("--checkpoint", required=True)
    build.add_argument("--checkpoint-sha256", required=True)
    build.add_argument("--output", required=True)
    build.add_argument("--top-units", type=int, default=64)
    build.add_argument("--crop-scale", type=float, default=4.0)
    build.add_argument("--device", default="cuda")
    build.add_argument("--sae-batch-tokens", type=int, default=4096)
    build.add_argument("--feature-batch-size", type=int, default=4)
    build.add_argument("--max-features", type=int, default=None)
    add_encoder_arguments(build)


def _build(args: argparse.Namespace) -> int:
    result = build_feature_index(
        cache_manifest_path=args.cache_manifest,
        unit_id=args.unit_id,
        checkpoint_path=args.checkpoint,
        expected_checkpoint_sha256=args.checkpoint_sha256,
        output_dir=args.output,
        encoder_config=encoder_mapping(args),
        top_units=args.top_units,
        crop_scale=args.crop_scale,
        device=args.device,
        sae_batch_tokens=args.sae_batch_tokens,
        feature_batch_size=args.feature_batch_size,
        max_features=args.max_features,
    )
    print(yaml.safe_dump(result, sort_keys=False))
    return 0
