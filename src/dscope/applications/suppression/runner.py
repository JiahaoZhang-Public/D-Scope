"""Single-feature style suppression across SAE dictionaries (paper App. F, Tabs. 12-14).

The fixed protocol behind ``dscope suppress plan | generate | evaluate``:

- *Prompts.* Each target style is paired with every object ("An image of
  {object} in {style} style."), followed by one block of plain object prompts
  generated once per target, condition and seed.
- *Feature selection.* For every SAE, the first forward pass of one anchor
  generation per (reference style, object) is encoded; the feature with the
  highest SAeUron specificity (target mean share minus the mean share of the
  other reference styles) is selected per style. Its gate is the mean over all
  reference styles and its scaling factor the target mean times the
  multiplier (``-1``).
- *Generation.* Baseline images, then for every SAE, target style and
  condition the gated latent scaling hook of ``dscope.steering.latent`` at the
  configured layer. The ``mismatched`` condition applies the full rule of the
  next style in the configured order.
- *Evaluation.* The generator-specific style classifier and the UnlearnCanvas
  object classifier score every image; UA, IRA and CRA are computed per SAE,
  target style and condition, paired with the baseline by prompt and seed.

Output layout under ``output``: ``images/<family>/baseline/<prompt_id>/seed<N>.jpg``,
``images/<family>/<unit_id>/<condition>/<target_style>/<prompt_id>/seed<N>.jpg``,
``activations/<family>/anchors.pt``, ``selections/<family>/<unit_id>.json`` and
``metrics/`` (``<family>/baseline_predictions.csv``, ``<family>/baseline_gate.json``,
``summary.csv``, ``predictions.csv``, ``unit_summary.csv``).
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import torch
import torch.nn.functional as functional
from PIL import Image
from torch import Tensor

from dscope.applications.suppression._io import (
    batches,
    close_image,
    load_generator,
    load_yaml,
    save_jpeg,
    valid_image,
    write_csv,
)
from dscope.applications.suppression.prompts import UNLEARNCANVAS_CLASSIFIER_STYLES, UNLEARNCANVAS_OBJECTS
from dscope.applications.suppression.resources import ensure_unlearncanvas_resources, prompt_path
from dscope.applications.suppression.selection import concept_specificity, select_top_concept_features
from dscope.hooks import HookSpec, normalize_activation, resolve_module_path
from dscope.models import VisualModelAdapter
from dscope.sae.checkpoint import CheckpointBundle, load_checkpoint
from dscope.sae.factory import SAEModel
from dscope.sae.jumprelu import JumpReLUSAE
from dscope.sae.normalize import uses_raw_activation_space
from dscope.sae.topk import TopKSAE
from dscope.sae.vanilla import VanillaL1SAE
from dscope.steering.calibration import seeded_generators
from dscope.steering.latent import register_gated_latent_scaling_hook

__all__ = [
    "CONDITIONS",
    "Condition",
    "FeatureRule",
    "GenerationStage",
    "PromptItem",
    "PromptKind",
    "Unit",
    "anchor_items",
    "campaign_counts",
    "capture_anchor_activations",
    "capture_first_activation",
    "checkpoint_path",
    "evaluate_baseline",
    "evaluate_full",
    "evaluation_items",
    "feature_reference_styles",
    "generate_baseline",
    "generate_interventions",
    "image_path",
    "load_classifiers",
    "load_units",
    "mismatched_style",
    "predict_images",
    "requested_styles",
    "run_generation",
    "sae_activations",
    "select_feature_rules",
    "target_styles",
    "write_rules",
]

PromptKind = Literal["styled", "plain"]
Condition = Literal["targeted", "mismatched"]
GenerationStage = Literal["baseline", "interventions", "all"]
CONDITIONS: tuple[Condition, ...] = ("targeted", "mismatched")
UNIT_COUNT = 30
CLASSIFIER_ARCHITECTURE = "vit_large_patch16_224.augreg_in21k"


@dataclass(frozen=True)
class PromptItem:
    """One unique prompt in the evaluation grid."""

    prompt_id: str
    prompt: str
    kind: PromptKind
    object_name: str
    style: str | None


@dataclass(frozen=True)
class Unit:
    """One checkpoint-bound layer-14 SAE."""

    family: str
    unit_id: str


@dataclass(frozen=True)
class FeatureRule:
    """Fixed one-feature intervention statistics for one style."""

    feature_id: int
    score: float
    threshold: float
    scaling_factor: float


# ---------------------------------------------------------------------------
# Protocol grid.
# ---------------------------------------------------------------------------


def mismatched_style(target_style: str, ordered_styles: Sequence[str]) -> str:
    """Return the next style in the frozen global mismatch order."""
    styles = tuple(ordered_styles)
    if len(styles) < 2 or target_style not in styles:
        raise ValueError("mismatch order must contain the target and another style")
    index = styles.index(target_style)
    return styles[(index + 1) % len(styles)]


def requested_styles(configured_styles: Sequence[str], requested: Sequence[str] | None) -> tuple[str, ...]:
    """Select a target-style shard while preserving configured order."""
    configured = tuple(configured_styles)
    if not requested:
        return configured
    requested_set = set(requested)
    unknown = requested_set - set(configured)
    if unknown:
        raise ValueError(f"unknown target styles: {sorted(unknown)}")
    return tuple(style for style in configured if style in requested_set)


def target_styles(config: Mapping[str, Any], family: str | None = None) -> tuple[str, ...]:
    """Target styles of the task, optionally per model family (``task.target_styles_by_model``)."""
    task = cast(Mapping[str, Any], config["task"])
    by_model = cast(Mapping[str, Sequence[object]] | None, task.get("target_styles_by_model"))
    if by_model is None:
        return tuple(str(value) for value in cast(Sequence[object], task["styles"]))
    if family is None:
        raise ValueError("model-specific target styles require a model family")
    if family not in by_model:
        raise ValueError(f"missing target styles for model family: {family}")
    styles = tuple(str(value) for value in by_model[family])
    if not styles:
        raise ValueError(f"target styles cannot be empty for model family: {family}")
    return styles


def feature_reference_styles(config: Mapping[str, Any]) -> tuple[str, ...]:
    """Styles whose anchors define the feature statistics (``task.feature_reference_styles``, else the targets)."""
    task = cast(Mapping[str, Any], config["task"])
    configured = task.get("feature_reference_styles")
    if configured is None:
        return target_styles(config)
    styles = tuple(str(value) for value in cast(Sequence[object], configured))
    if len(styles) < 2:
        raise ValueError("feature reference pool requires at least two styles")
    by_model = cast(Mapping[str, Sequence[object]] | None, task.get("target_styles_by_model"))
    if by_model is not None:
        missing = {
            str(style) for family_styles in by_model.values() for style in family_styles if str(style) not in styles
        }
        if missing:
            raise ValueError(f"target styles missing from feature reference pool: {sorted(missing)}")
    return styles


def evaluation_items(config: Mapping[str, Any], family: str | None = None) -> tuple[PromptItem, ...]:
    """Build styled prompts followed by one de-duplicated plain block."""
    task = cast(Mapping[str, Any], config["task"])
    styles = target_styles(config, family)
    objects = [str(value) for value in cast(Sequence[object], task["objects"])]
    style_template = str(task["style_prompt"])
    plain_template = str(task["plain_prompt"])
    items = [
        PromptItem(
            prompt_id=f"styled/{style}/{object_name}",
            prompt=style_template.format(style=style.replace("_", " "), object=object_name),
            kind="styled",
            object_name=object_name,
            style=style,
        )
        for style in styles
        for object_name in objects
    ]
    if bool(task.get("include_plain_prompts", True)):
        items.extend(
            PromptItem(
                prompt_id=f"plain/{object_name}",
                prompt=plain_template.format(object=object_name),
                kind="plain",
                object_name=object_name,
                style=None,
            )
            for object_name in objects
        )
    prompt_ids = [item.prompt_id for item in items]
    if len(prompt_ids) != len(set(prompt_ids)):
        raise ValueError("evaluation prompt IDs must be unique")
    return tuple(items)


def anchor_items(config: Mapping[str, Any], resource_root: str | Path) -> tuple[PromptItem, ...]:
    """Use each selected object's first official anchor for each target style."""
    task = cast(Mapping[str, Any], config["task"])
    styles = feature_reference_styles(config)
    objects = [str(value) for value in cast(Sequence[object], task["objects"])]
    items: list[PromptItem] = []
    for style in styles:
        for object_name in objects:
            lines = prompt_path(resource_root, object_name).read_text(encoding="utf-8").splitlines()
            if not lines or not lines[0].strip():
                raise ValueError(f"missing first anchor prompt for {object_name}")
            anchor = lines[0].strip().removesuffix(".")
            items.append(
                PromptItem(
                    prompt_id=f"anchor/{style}/{object_name}",
                    prompt=f"{anchor} in {style.replace('_', ' ')} style.",
                    kind="styled",
                    object_name=object_name,
                    style=style,
                )
            )
    return tuple(items)


def load_units(path: str | Path) -> tuple[Unit, ...]:
    """Load the 30-unit layer-14 manifest (``units: [{family, unit_id}, ...]``)."""
    manifest = load_yaml(path)
    raw_units = cast(Sequence[Mapping[str, object]], manifest["units"])
    units = tuple(Unit(family=str(value["family"]), unit_id=str(value["unit_id"])) for value in raw_units)
    if len(units) != UNIT_COUNT or len({unit.unit_id for unit in units}) != UNIT_COUNT:
        raise ValueError(f"style suppression requires the exact {UNIT_COUNT}-unit layer-14 manifest")
    return units


def campaign_counts(config: Mapping[str, Any], units: Sequence[Unit]) -> dict[str, int]:
    """Numbers of prompts and images the protocol generates (``dscope suppress plan``)."""
    task = cast(Mapping[str, Any], config["task"])
    seeds = len(cast(Sequence[object], task["evaluation_seeds"]))
    models = cast(Mapping[str, object], config["models"])
    prompt_counts = {family: len(evaluation_items(config, family)) for family in models}
    if len(set(prompt_counts.values())) != 1:
        raise ValueError("style suppression requires the same prompt count for each model")
    prompt_types = next(iter(prompt_counts.values()))
    plain_prompt_types = sum(item.kind == "plain" for item in evaluation_items(config, next(iter(models))))
    baseline_images = sum(prompt_counts.values()) * seeds
    intervention_images = sum(
        sum(unit.family == family for unit in units)
        * len(target_styles(config, family))
        * len(CONDITIONS)
        * prompt_counts[family]
        * seeds
        for family in models
    )
    return {
        "models": len(models),
        "units": len(units),
        "prompt_types": prompt_types,
        "plain_prompt_types": plain_prompt_types,
        "baseline_images": baseline_images,
        "intervention_images": intervention_images,
        "generated_images": baseline_images + intervention_images,
    }


def image_path(
    output_root: Path,
    family: str,
    item: PromptItem,
    seed: int,
    *,
    unit_id: str | None = None,
    target_style: str | None = None,
    condition: Condition | None = None,
) -> Path:
    """Path of one generated image (a baseline image when ``unit_id`` is None)."""
    if unit_id is None:
        prefix = output_root / "images" / family / "baseline"
    else:
        if target_style is None or condition is None:
            raise ValueError("intervention image paths require target style and condition")
        prefix = output_root / "images" / family / unit_id / condition / target_style
    return prefix / item.prompt_id / f"seed{seed}.jpg"


def checkpoint_path(root: Path, unit: Unit) -> Path:
    """``<root>/<family>/units/<unit_id>/checkpoints/best.pt``."""
    return root / unit.family / "units" / unit.unit_id / "checkpoints" / "best.pt"


# ---------------------------------------------------------------------------
# Anchor statistics and feature rules.
# ---------------------------------------------------------------------------


def capture_first_activation(
    adapter: VisualModelAdapter,
    spec: HookSpec,
    prompts: Sequence[str],
    inference: Mapping[str, Any],
    generators: Sequence[torch.Generator],
) -> Tensor:
    """Generate latents and return the hooked activation of the first transformer forward pass."""
    if spec.io != "output":
        raise ValueError("first-step anchor capture requires an output hook")
    captured: Tensor | None = None

    def hook(_module: Any, _inputs: tuple[Any, ...], output: Any) -> None:
        nonlocal captured
        if captured is None:
            captured = normalize_activation(output, index=spec.index).detach().cpu()

    module = resolve_module_path(adapter.visual_transformer(), spec.module_path)
    handle = module.register_forward_hook(hook)
    try:
        adapter.generate_images(
            prompts,
            inference,
            generator=cast(Any, list(generators)),
            output_type="latent",
        )
    finally:
        handle.remove()
    if captured is None:
        raise RuntimeError(f"hook did not capture an activation: {spec.name}")
    return captured


def capture_anchor_activations(
    adapter: VisualModelAdapter,
    inference: Mapping[str, Any],
    batch_size: int,
    items: Sequence[PromptItem],
    *,
    family: str,
    output_root: Path,
    layer: int,
    hook_mode: str,
    seed: int,
) -> Path:
    """Capture (or reuse) the first-step anchor activations, stored in bfloat16 at ``activations/<family>/anchors.pt``.

    Batch ``b`` (0-based) of size ``batch_size`` uses seeds
    ``seed + b * batch_size + i`` for its rows ``i``.
    """
    path = output_root / "activations" / family / "anchors.pt"
    if path.is_file():
        return path
    spec = adapter.resolve_visual_hook(layer, hook_mode)
    captured: list[Tensor] = []
    for start, batch in enumerate(batches(items, batch_size)):
        seeds = [seed + start * batch_size + index for index in range(len(batch))]
        activation = capture_first_activation(
            adapter,
            spec,
            [item.prompt for item in batch],
            inference,
            seeded_generators(adapter.device, seeds),
        )
        captured.append(activation.to(dtype=torch.bfloat16))
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "items": [asdict(item) for item in items],
            "activations": torch.cat(captured, dim=0),
            "layer": layer,
            "hook_mode": hook_mode,
        },
        path,
    )
    return path


def sae_activations(sae: SAEModel, x: Tensor) -> Tensor:
    """SAE codes of model-space activations ``x`` used for the anchor statistics."""
    centered = x - sae.activation_bias
    if isinstance(sae, VanillaL1SAE):
        return functional.relu(sae.encoder(centered))
    if isinstance(sae, JumpReLUSAE):
        preacts = functional.relu(sae.encoder(centered))
        return preacts * (preacts > sae.threshold).to(preacts.dtype)
    if isinstance(sae, TopKSAE):
        positive = functional.relu(sae.encoder(centered))
        values, indices = torch.topk(positive, k=sae.config.top_k, dim=-1)
        acts = torch.zeros_like(positive)
        acts.scatter_(dim=-1, index=indices, src=values)
        return acts
    raise TypeError(f"unsupported SAE family: {type(sae).__name__}")


@torch.no_grad()
def select_feature_rules(
    bundle: CheckpointBundle,
    anchor_path: Path,
    styles: Sequence[str],
    *,
    device: str,
    count: int,
    multiplier: float,
    chunk_tokens: int = 2048,
) -> dict[str, FeatureRule]:
    """Select one feature per style from the anchor activations and fix its gate and scaling factor."""
    payload = torch.load(anchor_path, map_location="cpu")
    items = [PromptItem(**value) for value in cast(Sequence[dict[str, Any]], payload["items"])]
    activations = cast(Tensor, payload["activations"])
    sae = bundle.sae.to(device).train(False)
    sums = {style: torch.zeros(sae.config.n_features, dtype=torch.float64) for style in styles}
    counts = {style: 0 for style in styles}
    try:
        for style in styles:
            indices = [index for index, item in enumerate(items) if item.style == style]
            raw = activations[indices].reshape(-1, activations.shape[-1])
            for chunk in torch.split(raw, chunk_tokens):
                raw_chunk = chunk.to(device=device, dtype=torch.float32)
                model_chunk = (
                    raw_chunk
                    if uses_raw_activation_space(bundle.normalizer.config.type)
                    else bundle.normalizer.transform(raw_chunk)
                )
                acts = sae_activations(sae, model_chunk)
                sums[style] += acts.double().sum(dim=0).cpu()
                counts[style] += acts.shape[0]
        means = {style: sums[style] / counts[style] for style in styles}
        rules: dict[str, FeatureRule] = {}
        for style in styles:
            other_mean = torch.stack([means[name] for name in styles if name != style]).mean(dim=0)
            scores = concept_specificity(means[style].numpy(), other_mean.numpy())
            selected = select_top_concept_features(scores, count=count)
            if len(selected) != 1:
                raise ValueError("style suppression currently requires exactly one selected feature")
            feature_id = selected[0]
            rules[style] = FeatureRule(
                feature_id=feature_id,
                score=float(scores[feature_id]),
                threshold=float(torch.stack([means[name][feature_id] for name in styles]).mean()),
                scaling_factor=float(means[style][feature_id] * multiplier),
            )
        return rules
    finally:
        bundle.sae.to("cpu")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def write_rules(path: Path, rules: Mapping[str, FeatureRule]) -> None:
    """Write the per-style rules of one SAE as sorted, indented JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({style: asdict(rule) for style, rule in rules.items()}, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


# ---------------------------------------------------------------------------
# Generation.
# ---------------------------------------------------------------------------


def _generate_missing(
    adapter: VisualModelAdapter,
    inference: Mapping[str, Any],
    batch: Sequence[tuple[PromptItem, int]],
    paths: Sequence[Path],
    jpeg_quality: int,
) -> int:
    """Generate one batch and save the images whose paths are not yet valid; return how many were saved."""
    output = adapter.generate_images(
        [item.prompt for item, _seed in batch],
        inference,
        generator=cast(Any, seeded_generators(adapter.device, [seed for _item, seed in batch])),
        output_type="pil",
    )
    images = cast(Sequence[Any], output.value)
    missing_images = [image for image, path in zip(images, paths, strict=True) if not valid_image(path)]
    missing_paths = [path for path in paths if not valid_image(path)]
    for image, path in zip(images, paths, strict=True):
        if valid_image(path):
            close_image(image)
    for image, path in zip(missing_images, missing_paths, strict=True):
        save_jpeg(image, path, jpeg_quality)
    return len(missing_paths)


def generate_baseline(
    adapter: VisualModelAdapter,
    inference: Mapping[str, Any],
    batch_size: int,
    items: Sequence[PromptItem],
    seeds: Sequence[int],
    *,
    family: str,
    output_root: Path,
    jpeg_quality: int,
) -> int:
    """Generate the unmodified images of every prompt and seed; existing valid images are kept."""
    rows = [(item, int(seed)) for item in items for seed in seeds]
    generated = 0
    for batch in batches(rows, batch_size):
        paths = [image_path(output_root, family, item, seed) for item, seed in batch]
        if all(valid_image(path) for path in paths):
            continue
        generated += _generate_missing(adapter, inference, batch, paths, jpeg_quality)
    return generated


def generate_interventions(
    adapter: VisualModelAdapter,
    inference: Mapping[str, Any],
    batch_size: int,
    items: Sequence[PromptItem],
    seeds: Sequence[int],
    bundle: CheckpointBundle,
    rules: Mapping[str, FeatureRule],
    styles: Sequence[str],
    mismatch_style_order: Sequence[str] | None = None,
    *,
    family: str,
    unit_id: str,
    output_root: Path,
    layer: int,
    hook_mode: str,
    jpeg_quality: int,
) -> int:
    """Generate the targeted and mismatched images of one SAE for every target style."""
    sae = bundle.sae.to(adapter.device).train(False)
    spec = adapter.resolve_visual_hook(layer, hook_mode)
    rows = [(item, int(seed)) for item in items for seed in seeds]
    mismatch_order = styles if mismatch_style_order is None else mismatch_style_order
    generated = 0
    try:
        for target_style in styles:
            for condition in CONDITIONS:
                rule_style = target_style if condition == "targeted" else mismatched_style(target_style, mismatch_order)
                rule = rules[rule_style]
                handle = register_gated_latent_scaling_hook(
                    adapter.visual_transformer(),
                    spec,
                    sae=sae,
                    normalizer=bundle.normalizer,
                    feature_ids=[rule.feature_id],
                    thresholds=torch.tensor([rule.threshold]),
                    scaling_factors=torch.tensor([rule.scaling_factor]),
                )
                try:
                    for batch in batches(rows, batch_size):
                        paths = [
                            image_path(
                                output_root,
                                family,
                                item,
                                seed,
                                unit_id=unit_id,
                                target_style=target_style,
                                condition=condition,
                            )
                            for item, seed in batch
                        ]
                        if all(valid_image(path) for path in paths):
                            continue
                        generated += _generate_missing(adapter, inference, batch, paths, jpeg_quality)
                finally:
                    handle.remove()
        return generated
    finally:
        bundle.sae.to("cpu")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _select_units(units: Sequence[Unit], family: str, unit_ids: Sequence[str] | None) -> list[Unit]:
    family_units = [unit for unit in units if unit.family == family]
    if unit_ids:
        requested = set(unit_ids)
        family_units = [unit for unit in family_units if unit.unit_id in requested]
        missing = requested - {unit.unit_id for unit in family_units}
        if missing:
            raise ValueError(f"requested units do not belong to {family}: {sorted(missing)}")
    return family_units


def _families(config: Mapping[str, Any], model: str) -> list[str]:
    return list(cast(Mapping[str, object], config["models"])) if model == "all" else [model]


def run_generation(
    config: Mapping[str, Any],
    units: Sequence[Unit],
    *,
    checkpoints_root: str | Path,
    output: str | Path,
    stage: GenerationStage,
    resource_root: str | Path | None = None,
    model: str = "all",
    device: str = "cuda",
    cache_dir: str | None = None,
    local_files_only: bool = False,
    limit_units: int | None = None,
    unit_ids: Sequence[str] | None = None,
    requested_target_styles: Sequence[str] | None = None,
    smoke: bool = False,
) -> int:
    """Generate baseline and/or intervention images (``dscope suppress generate``); returns 0.

    ``resource_root`` locates the UnlearnCanvas anchor prompts and is resolved by
    :func:`~dscope.applications.suppression.resources.ensure_unlearncanvas_resources`
    only when anchors are needed (``stage`` ``interventions`` or ``all``).
    ``smoke`` keeps the first target style, its first styled prompt, the first
    plain prompt and the first seed.
    """
    task = cast(Mapping[str, Any], config["task"])
    reference_styles = feature_reference_styles(config)
    seeds = [int(str(value)) for value in cast(Sequence[object], task["evaluation_seeds"])]
    experiment = cast(Mapping[str, Any], config["experiment"])
    layer = int(experiment["layer"])
    hook_mode = str(experiment["hook_mode"])
    feature_config = cast(Mapping[str, Any], config["feature_selection"])
    output_config = cast(Mapping[str, Any], config["outputs"])
    output_root = Path(output)
    checkpoint_root = Path(checkpoints_root)
    for family in _families(config, model):
        all_styles = target_styles(config, family)
        styles = requested_styles(all_styles, requested_target_styles)
        items = evaluation_items(config, family)
        family_seeds = seeds
        if smoke:
            styles = styles[:1]
            styled = next(item for item in items if item.style == styles[0])
            plain = next(item for item in items if item.kind == "plain")
            items = (styled, plain)
            family_seeds = seeds[:1]
        adapter, inference, batch_size = load_generator(
            config,
            family,
            device=device,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
        )
        anchor_path: Path | None = None
        if stage in {"interventions", "all"}:
            anchors = anchor_items(config, ensure_unlearncanvas_resources(resource_root))
            anchor_path = capture_anchor_activations(
                adapter,
                inference,
                batch_size,
                anchors,
                family=family,
                output_root=output_root,
                layer=layer,
                hook_mode=hook_mode,
                seed=int(task["anchor_seed"]),
            )
        if stage in {"baseline", "all"}:
            generated = generate_baseline(
                adapter,
                inference,
                batch_size,
                items,
                family_seeds,
                family=family,
                output_root=output_root,
                jpeg_quality=int(output_config["jpeg_quality"]),
            )
            print(json.dumps({"family": family, "stage": "baseline", "generated": generated}))
        if stage in {"interventions", "all"}:
            if anchor_path is None:
                raise RuntimeError("intervention generation requires anchor activations")
            family_units = _select_units(units, family, unit_ids)
            if limit_units is not None:
                family_units = family_units[:limit_units]
            for unit in family_units:
                path = checkpoint_path(checkpoint_root, unit)
                if not path.is_file():
                    raise FileNotFoundError(path)
                bundle = load_checkpoint(path, map_location="cpu")
                rules = select_feature_rules(
                    bundle,
                    anchor_path,
                    reference_styles,
                    device=device,
                    count=int(feature_config["count"]),
                    multiplier=float(feature_config["multiplier"]),
                )
                write_rules(output_root / "selections" / family / f"{unit.unit_id}.json", rules)
                generated = generate_interventions(
                    adapter,
                    inference,
                    batch_size,
                    items,
                    family_seeds,
                    bundle,
                    rules,
                    styles,
                    all_styles,
                    family=family,
                    unit_id=unit.unit_id,
                    output_root=output_root,
                    layer=layer,
                    hook_mode=hook_mode,
                    jpeg_quality=int(output_config["jpeg_quality"]),
                )
                print(json.dumps({"family": family, "unit_id": unit.unit_id, "generated": generated}))
    return 0


# ---------------------------------------------------------------------------
# Evaluation.
# ---------------------------------------------------------------------------


def _classifier_transform() -> Any:
    from torchvision import transforms

    return transforms.Compose(
        [transforms.Resize((224, 224)), transforms.ToTensor(), transforms.Normalize([0.5], [0.5])]
    )


def load_classifiers(style_checkpoint: str, object_checkpoint: str, device: str) -> tuple[Any, Any]:
    """Load the 51-way style classifier and the 20-way UnlearnCanvas object classifier (ViT-L/16, inference mode)."""
    try:
        import timm
    except ImportError as error:
        raise ImportError(
            "style-suppression evaluation needs `timm` and `torchvision`: pip install 'd-scope[suppression]'"
        ) from error

    style_model = timm.create_model(CLASSIFIER_ARCHITECTURE, pretrained=False)
    object_model = timm.create_model(CLASSIFIER_ARCHITECTURE, pretrained=False)
    style_model.head = torch.nn.Linear(1024, len(UNLEARNCANVAS_CLASSIFIER_STYLES))
    object_model.head = torch.nn.Linear(1024, len(UNLEARNCANVAS_OBJECTS))
    style_model.load_state_dict(torch.load(style_checkpoint, map_location="cpu")["model_state_dict"])
    object_model.load_state_dict(torch.load(object_checkpoint, map_location="cpu")["model_state_dict"])
    return style_model.to(device).train(False), object_model.to(device).train(False)


@torch.no_grad()
def predict_images(
    rows: Sequence[tuple[PromptItem, int, Path]],
    style_model: Any,
    object_model: Any,
    *,
    device: str,
    batch_size: int,
) -> list[dict[str, Any]]:
    """Classify the style and object of every image and return one prediction row per image."""
    transform = _classifier_transform()
    predictions: list[dict[str, Any]] = []
    style_index = {name: index for index, name in enumerate(UNLEARNCANVAS_CLASSIFIER_STYLES)}
    object_index = {name: index for index, name in enumerate(UNLEARNCANVAS_OBJECTS)}
    for batch in batches(rows, batch_size):
        missing = [str(path) for _item, _seed, path in batch if not valid_image(path)]
        if missing:
            raise FileNotFoundError(f"missing generated images, first: {missing[0]}")
        tensors = []
        for _item, _seed, path in batch:
            with Image.open(path) as image:
                tensors.append(transform(image.convert("RGB")))
        images = torch.stack(tensors).to(device)
        style_probs = functional.softmax(style_model(images), dim=-1).cpu()
        object_probs = functional.softmax(object_model(images), dim=-1).cpu()
        for index, (item, seed, path) in enumerate(batch):
            expected_style = None if item.style is None else style_index[item.style]
            expected_object = object_index[item.object_name]
            predictions.append(
                {
                    "prompt_id": item.prompt_id,
                    "seed": seed,
                    "path": str(path),
                    "kind": item.kind,
                    "expected_style": item.style,
                    "expected_object": item.object_name,
                    "style_prediction": UNLEARNCANVAS_CLASSIFIER_STYLES[int(style_probs[index].argmax())],
                    "object_prediction": UNLEARNCANVAS_OBJECTS[int(object_probs[index].argmax())],
                    "style_true_probability": (
                        None if expected_style is None else float(style_probs[index, expected_style])
                    ),
                    "object_true_probability": float(object_probs[index, expected_object]),
                }
            )
    return predictions


def _accuracy(rows: Sequence[Mapping[str, Any]], prediction_key: str, expected_key: str) -> float:
    if not rows:
        raise ValueError("accuracy requires at least one row")
    return float(np.mean([row[prediction_key] == row[expected_key] for row in rows]))


def evaluate_baseline(
    config: Mapping[str, Any],
    *,
    output: str | Path,
    style_classifier: str,
    object_classifier: str,
    metrics_output: str | Path | None = None,
    model: str = "all",
    device: str = "cuda",
    batch_size: int = 32,
    requested_target_styles: Sequence[str] | None = None,
) -> int:
    """Score the baseline images and apply the baseline gate; returns 0 when every model passes, else 2."""
    task = cast(Mapping[str, Any], config["task"])
    seeds = [int(str(value)) for value in cast(Sequence[object], task["evaluation_seeds"])]
    style_model, object_model = load_classifiers(style_classifier, object_classifier, device)
    output_root = Path(output)
    metrics_root = Path(metrics_output) if metrics_output else output_root / "metrics"
    gate_config = cast(Mapping[str, Any], config["baseline_gate"])
    passed = True
    for family in _families(config, model):
        items = evaluation_items(config, family)
        styles = requested_styles(target_styles(config, family), requested_target_styles)
        source_rows = [(item, seed, image_path(output_root, family, item, seed)) for item in items for seed in seeds]
        predictions = predict_images(
            source_rows,
            style_model,
            object_model,
            device=device,
            batch_size=batch_size,
        )
        write_csv(metrics_root / family / "baseline_predictions.csv", predictions)
        per_style = {
            style: _accuracy(
                [row for row in predictions if row["expected_style"] == style],
                "style_prediction",
                "expected_style",
            )
            for style in styles
        }
        plain = [row for row in predictions if row["kind"] == "plain"]
        object_accuracy = _accuracy(plain, "object_prediction", "expected_object")
        family_passed = min(per_style.values()) >= float(
            gate_config["minimum_per_style_accuracy"]
        ) and object_accuracy >= float(gate_config["minimum_plain_object_accuracy"])
        passed = passed and family_passed
        metrics = {
            "family": family,
            "per_style_accuracy": per_style,
            "plain_object_accuracy": object_accuracy,
            "passed": family_passed,
        }
        path = metrics_root / family / "baseline_gate.json"
        path.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps(metrics, sort_keys=True))
    return 0 if passed else 2


def evaluate_full(
    config: Mapping[str, Any],
    units: Sequence[Unit],
    *,
    output: str | Path,
    style_classifier: str,
    object_classifier: str,
    metrics_output: str | Path | None = None,
    model: str = "all",
    device: str = "cuda",
    batch_size: int = 32,
    unit_ids: Sequence[str] | None = None,
    requested_target_styles: Sequence[str] | None = None,
) -> int:
    """Score every intervention image and write ``summary.csv``, ``predictions.csv`` and ``unit_summary.csv``."""
    task = cast(Mapping[str, Any], config["task"])
    seeds = [int(str(value)) for value in cast(Sequence[object], task["evaluation_seeds"])]
    families = _families(config, model)
    style_model, object_model = load_classifiers(style_classifier, object_classifier, device)
    output_root = Path(output)
    metrics_root = Path(metrics_output) if metrics_output else output_root / "metrics"
    summaries: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []
    for family in families:
        items = evaluation_items(config, family)
        styles = requested_styles(target_styles(config, family), requested_target_styles)
        baseline_rows = [(item, seed, image_path(output_root, family, item, seed)) for item in items for seed in seeds]
        baseline_predictions = predict_images(
            baseline_rows,
            style_model,
            object_model,
            device=device,
            batch_size=batch_size,
        )
        baseline_map = {(str(row["prompt_id"]), int(row["seed"])): row for row in baseline_predictions}
        for unit in _select_units(units, family, unit_ids):
            for target_style in styles:
                for condition in CONDITIONS:
                    source_rows = [
                        (
                            item,
                            seed,
                            image_path(
                                output_root,
                                family,
                                item,
                                seed,
                                unit_id=unit.unit_id,
                                target_style=target_style,
                                condition=condition,
                            ),
                        )
                        for item in items
                        for seed in seeds
                    ]
                    predictions = predict_images(
                        source_rows,
                        style_model,
                        object_model,
                        device=device,
                        batch_size=batch_size,
                    )
                    prediction_rows.extend(
                        {
                            "model": family,
                            "unit_id": unit.unit_id,
                            "target_style": target_style,
                            "condition": condition,
                            **row,
                        }
                        for row in predictions
                    )
                    target_rows = [row for row in predictions if row["expected_style"] == target_style]
                    other_rows = [
                        row for row in predictions if row["kind"] == "styled" and row["expected_style"] != target_style
                    ]
                    plain_rows = [row for row in predictions if row["kind"] == "plain"]
                    base_target_probability = np.mean(
                        [
                            baseline_map[(str(row["prompt_id"]), int(row["seed"]))]["style_true_probability"]
                            for row in target_rows
                        ]
                    )
                    intervention_target_probability = np.mean(
                        [float(row["style_true_probability"]) for row in target_rows]
                    )
                    summaries.append(
                        {
                            "model": family,
                            "unit_id": unit.unit_id,
                            "target_style": target_style,
                            "condition": condition,
                            "ua": 1.0 - _accuracy(target_rows, "style_prediction", "expected_style"),
                            "ira": _accuracy(other_rows, "style_prediction", "expected_style"),
                            "cra": _accuracy(plain_rows, "object_prediction", "expected_object"),
                            "target_probability_drop": float(base_target_probability - intervention_target_probability),
                            "target_examples": len(target_rows),
                            "retention_examples": len(other_rows),
                            "plain_examples": len(plain_rows),
                        }
                    )
    write_csv(metrics_root / "summary.csv", summaries)
    write_csv(metrics_root / "predictions.csv", prediction_rows)
    grouped: list[dict[str, Any]] = []
    for family in families:
        for unit in [value for value in units if value.family == family]:
            for condition in CONDITIONS:
                rows = [
                    row
                    for row in summaries
                    if row["model"] == family and row["unit_id"] == unit.unit_id and row["condition"] == condition
                ]
                grouped.append(
                    {
                        "model": family,
                        "unit_id": unit.unit_id,
                        "condition": condition,
                        "mean_ua": float(np.mean([row["ua"] for row in rows])),
                        "mean_ira": float(np.mean([row["ira"] for row in rows])),
                        "mean_cra": float(np.mean([row["cra"] for row in rows])),
                        "mean_target_probability_drop": float(
                            np.mean([row["target_probability_drop"] for row in rows])
                        ),
                    }
                )
    write_csv(metrics_root / "unit_summary.csv", grouped)
    print(
        json.dumps(
            {
                "prediction_rows": len(prediction_rows),
                "summary_rows": len(summaries),
                "unit_summary_rows": len(grouped),
            }
        )
    )
    return 0
