"""``dscope steer``: single-feature SAE steering of image generation (paper Sec. 3.3).

Two modes (``dscope.steering.run``):

- **Paper mode**, ``--rho``: relative-L2 strength ``rho * R(t)``. The
  generator is a model environment of a benchmark protocol (``--protocol``
  with ``--environment``, or with ``--run-config`` and ``--family``), ``R(t)``
  its calibration record (``--residual-rms``, from ``dscope bench calibrate``),
  the feature ``--feature ID`` or the top match of ``--query TEXT
  [--contrastive BASE] --index MANIFEST``, and the steered region
  ``--mask PNG`` (the whole image without one). For a benchmark case this is
  the intervention of ``dscope bench generate``.
- **Legacy mode**, ``--alpha``: the fixed-strength command of the legacy
  implementation, ``alpha`` times the decoder direction on every token; not
  the paper's strength. Takes a YAML ``--config``, and arguments the command
  does not recognize are dotted config overrides (``--runtime.device=cpu``).
"""

from __future__ import annotations

import argparse
import json
from typing import Any

from dscope.cli._common import load_config_with_overrides, resolve_device
from dscope.steering.run import (
    ALPHA_SCALES,
    FeatureQuery,
    resolve_prompts,
    run_decoder_direction_steering,
    run_relative_l2_steering,
)

__all__ = ["register"]

_DESCRIPTION = """\
Steer image generation with one SAE feature.

Paper mode (--rho, the paper's steering, Sec. 3.3): add the feature's decoder
direction to every token of the region mask at every denoising step with L2
norm rho * R(t), where R(t) is the calibrated residual RMS of the step. The
generator is a model environment of a benchmark protocol; for a benchmark case
the result is the intervention of `dscope bench generate`.

Legacy mode (--alpha, not the paper's strength): add alpha times the decoder
direction to every token, configured by a YAML --config with dotted overrides.
"""

# Flags of one mode that the other mode rejects, with their "unset" defaults.
_PAPER_ONLY = {
    "protocol": None,
    "environment": None,
    "run_config": None,
    "family": None,
    "residual_rms": None,
    "mask": None,
    "query": None,
    "contrastive": None,
    "index": None,
    "device": None,
    "cache_dir": None,
    "local_files_only": False,
}
_LEGACY_ONLY = {
    "config": None,
    "alpha_scale": None,
    "model_checkpoint": None,
    "layer": None,
    "hook_name": None,
    "allow_normalized_direction": False,
}


def register(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Add the ``steer`` command."""
    parser = subparsers.add_parser(
        "steer",
        help="Steer image generation with one SAE feature (paper mode: --rho; legacy fixed strength: --alpha).",
        description=_DESCRIPTION,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    def handler(args: argparse.Namespace, extras: list[str]) -> int:
        return _steer(parser, args, extras)

    parser.set_defaults(handler=handler)

    parser.add_argument("--sae", required=True, help="SAE checkpoint path, run directory or hf:// reference.")
    parser.add_argument("--feature", type=int, help="SAE feature ID to steer (paper mode: or --query).")
    parser.add_argument("--prompt", action="append", help="Prompt to generate. Repeat for a batch.")
    parser.add_argument("--prompt-file", help="Text file or JSONL file containing prompts.")
    parser.add_argument("--output-dir", required=True, help="Directory for steered images and metadata.")
    parser.add_argument(
        "--seed",
        type=int,
        help="Generation seed of every prompt (paper mode default: 0; legacy: the config's inference/data seed).",
    )
    parser.add_argument(
        "--image-format",
        default="png",
        choices=("png", "jpg", "jpeg", "webp"),
        help="Saved image format.",
    )
    parser.add_argument("--no-baseline", action="store_true", help="Do not save the unsteered images.")

    paper = parser.add_argument_group("paper mode: relative-L2 strength rho * R(t) (the paper's steering, Sec. 3.3)")
    paper.add_argument(
        "--rho",
        action="append",
        type=float,
        help="Relative-L2 strength: per-token delta norm rho * R(t). Repeat for a sweep.",
    )
    paper.add_argument(
        "--protocol", help="Benchmark protocol with model_environments, e.g. configs/paper/steering_benchmark/run.yaml."
    )
    paper.add_argument("--environment", help="ID of one model environment of the protocol, e.g. sana_student_default.")
    paper.add_argument("--run-config", help="Run config naming one environment per family (with --family).")
    paper.add_argument("--family", choices=["sana", "nitro"], help="Family of the run-config environment.")
    paper.add_argument("--residual-rms", help="R(t) calibration record of the environment (`dscope bench calibrate`).")
    paper.add_argument(
        "--mask", help="Region mask image (white = steer), resized to the token grid; default: the whole image."
    )
    paper.add_argument("--query", help="Retrieve the feature for this text from --index instead of --feature.")
    paper.add_argument(
        "--contrastive", metavar="BASE", help="Base concept to subtract: the contrastive query 'QUERY - BASE'."
    )
    paper.add_argument("--index", help="Feature-index manifest.json (or its directory) bound to the checkpoint.")
    paper.add_argument("--device", help="Generation and text-encoder device (default: auto, CUDA when available).")
    paper.add_argument("--cache-dir", help="Hugging Face cache directory.")
    paper.add_argument("--local-files-only", action="store_true", help="Load models from the local cache only.")

    legacy = parser.add_argument_group(
        "legacy mode: fixed alpha on every token (the legacy command; not the paper's strength)"
    )
    legacy.add_argument(
        "--alpha",
        action="append",
        type=float,
        help="Fixed strength in raw residual units. Repeat for a sweep; negative values suppress.",
    )
    legacy.add_argument(
        "--config",
        help="YAML with model, activation.hooks, activation.layer, inference and runtime.device.",
    )
    legacy.add_argument(
        "--alpha-scale",
        choices=tuple(sorted(ALPHA_SCALES)),
        help="Multiply alpha by a checkpoint input statistic (default: raw, no scaling).",
    )
    legacy.add_argument("--model-checkpoint", help="Override the configured Diffusers checkpoint path.")
    legacy.add_argument("--layer", type=int, help="Override activation layer.")
    legacy.add_argument("--hook-name", help="Override hook name.")
    legacy.add_argument(
        "--allow-normalized-direction",
        action="store_true",
        help="Allow direct decoder-direction steering for non-raw normalizer checkpoints.",
    )


def _given(args: argparse.Namespace, flags: dict[str, Any]) -> list[str]:
    return ["--" + name.replace("_", "-") for name, unset in flags.items() if getattr(args, name) != unset]


def _steer(parser: argparse.ArgumentParser, args: argparse.Namespace, overrides: list[str]) -> int:
    if (args.rho is None) == (args.alpha is None):
        parser.error("give --rho (paper mode, relative-L2 rho * R(t)) or --alpha (legacy fixed strength), not both")
    if args.rho is not None:
        return _steer_relative_l2(parser, args, overrides)
    return _steer_legacy(parser, args, overrides)


def _steer_relative_l2(parser: argparse.ArgumentParser, args: argparse.Namespace, overrides: list[str]) -> int:
    from dscope.bench.environments import resolve_run_environment
    from dscope.models.environment import load_yaml_mapping, resolve_environment
    from dscope.steering.calibration import load_residual_rms

    if overrides:
        parser.error(f"unrecognized arguments: {' '.join(overrides)} (paper mode takes no config overrides)")
    legacy_flags = _given(args, _LEGACY_ONLY)
    if legacy_flags:
        parser.error(f"{', '.join(legacy_flags)} belong to the legacy --alpha mode")
    if not args.protocol or not args.residual_rms:
        parser.error("paper mode requires --protocol and --residual-rms")
    if bool(args.environment) == bool(args.run_config):
        parser.error("paper mode requires --environment or --run-config (with --family)")
    if args.run_config and not args.family:
        parser.error("--run-config requires --family")
    if (args.feature is None) == (args.query is None):
        parser.error("give the feature as --feature ID or --query TEXT (with --index)")
    if args.query is not None and not args.index:
        parser.error("--query requires --index")
    if args.query is None and (args.index or args.contrastive is not None):
        parser.error("--index and --contrastive apply to --query")
    if args.query is not None and not args.query.strip():
        parser.error("--query must not be empty")
    if args.contrastive is not None and not args.contrastive.strip():
        parser.error("--contrastive BASE must not be empty; omit it for the direct query")

    device = resolve_device(args.device or "auto")
    protocol = load_yaml_mapping(args.protocol)
    if args.run_config:
        run_config = load_yaml_mapping(args.run_config)
        environment = resolve_run_environment(
            protocol,
            run_config,
            args.family,
            device=device,
            cache_dir=args.cache_dir,
            local_files_only=args.local_files_only,
            load_vae=True,
        )
        experiment = run_config["run"]
    else:
        environment = resolve_environment(
            protocol,
            args.environment,
            device=device,
            cache_dir=args.cache_dir,
            local_files_only=args.local_files_only,
        )
        experiment = protocol["experiment"]
    layer, hook_mode = int(experiment["layer"]), str(experiment["hook_mode"])
    residual_rms_by_step = load_residual_rms(
        args.residual_rms, environment=environment, layer=layer, hook_mode=hook_mode
    )
    retrieval = protocol.get("retrieval")
    encoder = retrieval.get("encoder") if isinstance(retrieval, dict) else None
    query = None if args.query is None else FeatureQuery(text=args.query, index_path=args.index, base=args.contrastive)
    summary = run_relative_l2_steering(
        environment,
        layer=layer,
        hook_mode=hook_mode,
        checkpoint_path=args.sae,
        residual_rms_by_step=residual_rms_by_step,
        rhos=args.rho,
        prompts=resolve_prompts(inline_prompts=args.prompt, prompt_file=args.prompt_file),
        seed=0 if args.seed is None else int(args.seed),
        output_dir=args.output_dir,
        feature_id=args.feature,
        query=query,
        mask_path=args.mask,
        save_baseline=not bool(args.no_baseline),
        image_format=args.image_format,
        cache_dir=args.cache_dir,
        local_files_only=args.local_files_only,
        retrieval_encoder=encoder if isinstance(encoder, dict) else None,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def _steer_legacy(parser: argparse.ArgumentParser, args: argparse.Namespace, overrides: list[str]) -> int:
    paper_flags = _given(args, _PAPER_ONLY)
    if paper_flags:
        parser.error(f"{', '.join(paper_flags)} belong to the paper --rho mode")
    if not args.config or args.feature is None:
        parser.error("legacy mode requires --config and --feature")
    config = load_config_with_overrides(args.config, overrides)
    prompts = resolve_prompts(inline_prompts=args.prompt, prompt_file=args.prompt_file)
    summary = run_decoder_direction_steering(
        config,
        checkpoint_path=args.sae,
        feature_id=args.feature,
        alphas=args.alpha,
        prompts=prompts,
        output_dir=args.output_dir,
        model_checkpoint=args.model_checkpoint,
        layer=args.layer,
        hook_name=args.hook_name,
        seed=args.seed,
        image_format=args.image_format,
        save_baseline=not bool(args.no_baseline),
        allow_normalized_direction=bool(args.allow_normalized_direction),
        alpha_scale=args.alpha_scale or "raw",
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0
