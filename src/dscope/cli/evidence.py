"""``dscope evidence``: feature evidence (paper Sec. 3.1) for any SAE family.

- ``dscope evidence cache``: generate the shared held-out image/activation cache
  of one model environment (``dscope.evidence.cache``).
- ``dscope evidence collect``: build one feature-range catalog shard from the
  cache: top unique-image evidence, feature cards, SigLIP 2 visual centroids
  (``dscope.evidence.catalog``).
- ``dscope evidence finalize``: merge one unit's catalog shards into a loadable
  catalog and feature index (``dscope.index.finalize``).
- ``dscope evidence export-calibration``: package the cache images and prompts
  as Parquet.

Results are printed as YAML.
"""

from __future__ import annotations

import argparse

import yaml

from dscope.cli._common import add_group, add_strict_command
from dscope.evidence.cache import build_activation_cache
from dscope.evidence.catalog import build_catalog_shard, export_calibration_dataset
from dscope.evidence.encoders import SIGLIP2_MODEL, siglip2_encoder_mapping
from dscope.index.finalize import finalize_catalog_unit


def register(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Add the ``evidence`` group and its commands."""
    commands = add_group(subparsers, "evidence", help_text="Collect visual evidence for SAE features.")

    cache = add_strict_command(
        commands,
        "cache",
        help_text="Generate the shared held-out image/activation cache of one model environment.",
        handler=_cache,
    )
    cache.add_argument("--protocol", required=True)
    cache.add_argument("--environment", required=True)
    cache.add_argument("--prompts", required=True)
    cache.add_argument(
        "--all-prompts",
        action="store_true",
        help="Use the first --image-count rows of a dedicated prompt file without applying the paper split.",
    )
    cache.add_argument("--output", required=True)
    cache.add_argument("--image-count", type=int, default=1000)
    cache.add_argument("--prompt-batch-size", type=int, default=8)
    cache.add_argument("--generation-seed-offset", type=int, default=20000)
    cache.add_argument("--jpeg-quality", type=int, default=90)
    cache.add_argument("--device", default="cuda")
    cache.add_argument("--cache-dir", default=None)
    cache.add_argument("--local-files-only", action="store_true")

    collect = add_strict_command(
        commands,
        "collect",
        help_text="Build one feature-range catalog shard from a shared activation cache.",
        handler=_collect,
    )
    collect.add_argument("--cache-manifest", required=True)
    collect.add_argument("--unit-id", required=True)
    collect.add_argument("--checkpoint", required=True)
    collect.add_argument("--checkpoint-sha256", required=True)
    collect.add_argument("--output", required=True)
    collect.add_argument("--feature-start", type=int, required=True)
    collect.add_argument("--feature-end", type=int, required=True)
    collect.add_argument("--top-units", type=int, default=64)
    collect.add_argument("--crop-scale", type=float, default=4.0)
    collect.add_argument("--device", default="cuda")
    collect.add_argument("--sae-batch-tokens", type=int, default=4096)
    collect.add_argument("--feature-batch-size", type=int, default=4)
    collect.add_argument("--parquet-rows-per-shard", type=int, default=256)
    collect.add_argument("--card-quality", type=int, default=80)
    add_encoder_arguments(collect)

    finalize = add_strict_command(
        commands,
        "finalize",
        help_text="Merge one unit's contiguous catalog shards into a loadable catalog and feature index.",
        handler=_finalize,
    )
    finalize.add_argument("--shard", dest="shards", action="append", required=True)
    finalize.add_argument("--output", required=True)

    calibration = add_strict_command(
        commands,
        "export-calibration",
        help_text="Package calibration images and prompt metadata as Parquet.",
        handler=_export_calibration,
    )
    calibration.add_argument("--cache-manifest", required=True)
    calibration.add_argument("--output", required=True)
    calibration.add_argument("--rows-per-shard", type=int, default=500)


def add_encoder_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the SigLIP 2 image-encoder options shared by ``evidence collect`` and ``index build``."""
    parser.add_argument("--encoder-model", default=SIGLIP2_MODEL)
    parser.add_argument("--encoder-revision", required=True)
    parser.add_argument("--encoder-batch-size", type=int, default=64)


def encoder_mapping(args: argparse.Namespace) -> dict[str, object]:
    """Return the visual-encoder mapping selected by ``add_encoder_arguments`` options."""
    return siglip2_encoder_mapping(
        model_name=args.encoder_model,
        revision=args.encoder_revision,
        device=args.device,
        batch_size=args.encoder_batch_size,
    )


def _print(result: object) -> int:
    print(yaml.safe_dump(result, sort_keys=False))
    return 0


def _cache(args: argparse.Namespace) -> int:
    return _print(
        build_activation_cache(
            protocol_path=args.protocol,
            environment_id=args.environment,
            prompt_path=args.prompts,
            all_prompts=args.all_prompts,
            output_dir=args.output,
            image_count=args.image_count,
            prompt_batch_size=args.prompt_batch_size,
            generation_seed_offset=args.generation_seed_offset,
            device=args.device,
            cache_dir=args.cache_dir,
            local_files_only=args.local_files_only,
            jpeg_quality=args.jpeg_quality,
        )
    )


def _collect(args: argparse.Namespace) -> int:
    return _print(
        build_catalog_shard(
            cache_manifest_path=args.cache_manifest,
            unit_id=args.unit_id,
            checkpoint_path=args.checkpoint,
            expected_checkpoint_sha256=args.checkpoint_sha256,
            output_dir=args.output,
            encoder_config=encoder_mapping(args),
            feature_start=args.feature_start,
            feature_end=args.feature_end,
            top_units=args.top_units,
            crop_scale=args.crop_scale,
            device=args.device,
            sae_batch_tokens=args.sae_batch_tokens,
            feature_batch_size=args.feature_batch_size,
            parquet_rows_per_shard=args.parquet_rows_per_shard,
            card_quality=args.card_quality,
        )
    )


def _finalize(args: argparse.Namespace) -> int:
    return _print(finalize_catalog_unit(shard_dirs=args.shards, output_dir=args.output))


def _export_calibration(args: argparse.Namespace) -> int:
    return _print(
        export_calibration_dataset(
            cache_manifest_path=args.cache_manifest,
            output_dir=args.output,
            rows_per_shard=args.rows_per_shard,
        )
    )
