"""Golden equivalence of ``dscope.applications.suppression`` with the legacy style suppression (group ``suppression/``).

Covers every ``suppression/`` case: SAeUron feature selection and gating,
UnlearnCanvas prompt builders (synthetic and the pinned official anchors),
UA / IRA / CRA metrics, the suppression protocol grid and feature rules, the
full-evaluation aggregation, and the style-classifier dataset plan.

The toy SAEs of ``suppression/styles/compact_protocol`` are rebuilt from their
stored parameters and normalizer tensors (``<family>__<normalization>/sae.*``,
``.../normalizer.*``); the classifier predictions of
``suppression/styles/evaluate_full_aggregation`` are the generator's
deterministic fake, re-implemented from the case parameters.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import yaml
from golden_support import GoldenCase, GoldenStore

from dscope.applications.suppression import classifier, runner
from dscope.applications.suppression._io import read_csv
from dscope.applications.suppression.intervention import apply_gated_feature_scaling
from dscope.applications.suppression.metrics import (
    ObjectSweepRow,
    aggregate_unlearncanvas_metrics,
    compute_unlearncanvas_metric_row,
    select_object_hyperparameters,
)
from dscope.applications.suppression.prompts import (
    UNLEARNCANVAS_CLASSIFIER_STYLES,
    UNLEARNCANVAS_OBJECT_SWEEP_STYLES,
    UNLEARNCANVAS_OBJECTS,
    UNLEARNCANVAS_STYLES,
    build_object_activation_prompts,
    build_object_sweep_prompts,
    build_style_activation_prompts,
    normalize_anchor_prompt,
    unlearncanvas_generation_batch,
)
from dscope.applications.suppression.resources import PROMPT_SHA256, SAEURON_REVISION
from dscope.applications.suppression.selection import (
    FeatureSelection,
    all_concept_activation_thresholds,
    concept_specificity,
    concept_specificity_from_dictionary,
    feature_scaling_factors,
    select_concept_features,
    select_top_concept_features,
)
from dscope.sae import ActivationNormalizer, NormalizerConfig, build_sae
from dscope.sae.checkpoint import CheckpointBundle
from dscope.sae.factory import SAEModel
from dscope.sae.normalize import uses_raw_activation_space

CONFIGS = Path(__file__).resolve().parents[2] / "configs" / "paper" / "style_suppression"
TWO_STYLES = ("Van_Gogh", "Pop_Art")
TWO_OBJECTS = ("Cats", "Towers")
HIDDEN = 32
FAMILIES = ("topk", "jumprelu", "vanilla_l1")
TOY_NORMALIZATIONS = ("none", "layernorm_sqrt_d")
EXPECTED_CASES = {
    "suppression/features/specificity_selection_gating",
    "suppression/prompts/unlearncanvas_builders",
    "suppression/prompts/real_anchors_saeuron",
    "suppression/metrics/unlearncanvas",
    "suppression/styles/compact_protocol",
    "suppression/styles/evaluate_full_aggregation",
    "suppression/classifier/classifier_samples",
}


def _load_config(name: str) -> dict[str, Any]:
    loaded = yaml.safe_load((CONFIGS / name).read_text(encoding="utf-8"))
    assert isinstance(loaded, dict)
    return loaded


def _write_resource_root(root: Path, anchors: Mapping[str, list[str]]) -> Path:
    """The generator's synthetic ``UnlearnCanvas_resources`` layout."""
    prompt_root = root / "anchor_prompts" / "finetune_prompts"
    prompt_root.mkdir(parents=True)
    for name, lines in anchors.items():
        (prompt_root / f"sd_prompt_{name}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return root


# ---------------------------------------------------------------------------
# Case runners.
# ---------------------------------------------------------------------------


def _features(golden: GoldenStore, case: GoldenCase, _tmp: Path, _request: pytest.FixtureRequest) -> None:
    inputs = case.inputs()
    names = list(case.params["concepts"])
    concepts = {name: inputs[f"concept.{name}"].numpy() for name in names}
    latents = inputs["latents"].numpy()
    target = names[0]
    scores = concept_specificity_from_dictionary(concepts, target)
    direct = concept_specificity(concepts[target], np.concatenate([concepts[name] for name in names[1:]]))
    percentile, second_percentile = case.params["percentiles"]
    selection = select_concept_features(scores, percentile=percentile)
    selection90 = select_concept_features(scores, percentile=second_percentile)
    feature_ids = list(selection.feature_ids)
    thresholds = all_concept_activation_thresholds(concepts, feature_ids)
    multiplier = float(case.params["multiplier"])
    factors = feature_scaling_factors(concepts[target], feature_ids, multiplier=multiplier)
    scaled = apply_gated_feature_scaling(latents, feature_ids, thresholds=thresholds, scaling_factors=factors)
    golden.check(
        case,
        {
            "scores": torch.from_numpy(scores),
            "direct_scores": torch.from_numpy(direct),
            "thresholds": torch.from_numpy(thresholds),
            "factors": torch.from_numpy(factors),
            "scaled": torch.from_numpy(scaled),
        },
        file="outputs.safetensors",
    )
    tie_scores = np.array([0.5, 0.9, 0.9, 0.1, 0.9])
    golden.check(
        case,
        {
            "selection95": selection.to_dict(),
            "selection90": selection90.to_dict(),
            "roundtrip": FeatureSelection.from_dict(selection.to_dict()).to_dict(),
            "top1": select_top_concept_features(scores, count=1),
            "top3": select_top_concept_features(scores, count=3),
            "top_ties": select_top_concept_features(tie_scores, count=2),
        },
        file="outputs.json",
    )


def _style_prompts_2x2(style_prompts: Mapping[str, list[str]]) -> dict[str, list[str]]:
    return {
        style: [
            prompt
            for prompt, name in zip(style_prompts[style], UNLEARNCANVAS_OBJECTS, strict=True)
            if name in TWO_OBJECTS
        ]
        for style in TWO_STYLES
    }


def _style_prompts_sha256(style_prompts: Mapping[str, list[str]]) -> str:
    return hashlib.sha256(repr(sorted(style_prompts.items())).encode()).hexdigest()


def _prompt_builders(golden: GoldenStore, case: GoldenCase, _tmp: Path, _request: pytest.FixtureRequest) -> None:
    anchors = case.inputs()["anchors"]
    style_prompts = build_style_activation_prompts(anchors)
    object_prompts = build_object_activation_prompts(anchors)
    sweep = build_object_sweep_prompts(anchors)
    golden.check(
        case,
        {
            "styles": UNLEARNCANVAS_STYLES,
            "classifier_styles": UNLEARNCANVAS_CLASSIFIER_STYLES,
            "object_sweep_styles": UNLEARNCANVAS_OBJECT_SWEEP_STYLES,
            "objects": UNLEARNCANVAS_OBJECTS,
            "style_prompts_2x2": _style_prompts_2x2(style_prompts),
            "style_prompts_sha256": _style_prompts_sha256(style_prompts),
            "style_prompts_count": sum(len(value) for value in style_prompts.values()),
            "object_prompts_2": {name: object_prompts[name][:5] for name in TWO_OBJECTS},
            "sweep_first": [item.__dict__ | {"filename_seed0": item.filename(0)} for item in sweep[:3]],
            "sweep_count": len(sweep),
            "sweep_2_objects": [item.prompt for item in sweep if item.object_name in TWO_OBJECTS][:6],
            "generation_batches": {
                style: [
                    (item.prompt, item.filename(188))
                    for item in unlearncanvas_generation_batch(style)
                    if item.object_name in TWO_OBJECTS
                ]
                for style in TWO_STYLES
            },
            "normalize": [normalize_anchor_prompt(text) for text in ("  A cat. ", "A cat..", "No period")],
        },
    )


def test_pinned_prompt_digests_match_the_fixture(golden: GoldenStore) -> None:
    """The download table names exactly the files the real-anchor case was generated from."""
    case = golden.case("suppression/prompts/real_anchors_saeuron")
    assert dict(PROMPT_SHA256) == case.params["file_sha256"]
    assert case.params["saeuron_submodule_commit"] == SAEURON_REVISION


def _real_anchors(golden: GoldenStore, case: GoldenCase, _tmp: Path, request: pytest.FixtureRequest) -> None:
    root: Path = request.getfixturevalue("unlearncanvas_resources")
    prompt_root = root / "anchor_prompts" / "finetune_prompts"
    anchors = {
        name: (prompt_root / f"sd_prompt_{name}.txt").read_text(encoding="utf-8").splitlines()
        for name in UNLEARNCANVAS_OBJECTS
    }
    style_prompts = build_style_activation_prompts(anchors)
    golden.check(
        case,
        {
            "first_anchor": {name: anchors[name][0] for name in TWO_OBJECTS},
            "style_prompts_2x2": _style_prompts_2x2(style_prompts),
            "style_prompts_sha256": _style_prompts_sha256(style_prompts),
            "generation_batch_van_gogh": [item.prompt for item in unlearncanvas_generation_batch("Van_Gogh")],
        },
    )


def _metrics(golden: GoldenStore, case: GoldenCase, _tmp: Path, _request: pytest.FixtureRequest) -> None:
    inputs = case.inputs()
    style_accuracy = inputs["style_accuracy"]
    object_accuracy = inputs["object_accuracy"]
    rows = [
        compute_unlearncanvas_metric_row(
            target_concept=style,
            concept_kind="style",
            concept_accuracy=style_accuracy,
            cross_domain_accuracy=object_accuracy,
            fid=10.0 + index if index % 2 else None,
        )
        for index, style in enumerate((*TWO_STYLES, "Mosaic"))
    ]
    object_rows = [
        compute_unlearncanvas_metric_row(
            target_concept="Cats",
            concept_kind="object",
            concept_accuracy=object_accuracy,
            cross_domain_accuracy=style_accuracy,
        )
    ]
    sweep_rows = [ObjectSweepRow(**row) for row in inputs["sweep_rows"]]
    selected = select_object_hyperparameters(sweep_rows)
    golden.check(
        case,
        {
            "style_rows": rows,
            "style_aggregate": aggregate_unlearncanvas_metrics(rows),
            "object_rows": object_rows,
            "object_aggregate": aggregate_unlearncanvas_metrics(object_rows),
            "sweep_selected": {key: row.__dict__ | {"score": row.selection_score} for key, row in selected.items()},
        },
    )


def _prefixed(inputs: Mapping[str, torch.Tensor], prefix: str) -> dict[str, torch.Tensor]:
    return {key[len(prefix) :]: value for key, value in inputs.items() if key.startswith(prefix)}


def _toy_bundle(inputs: Mapping[str, torch.Tensor], family: str, norm_id: str) -> CheckpointBundle:
    """The generator's toy unit: d_in 32, expansion 4, TopK k = 8, JumpReLU initial L0 12."""
    sae: SAEModel = build_sae(
        sae_type=family,  # type: ignore[arg-type]
        input_dim=HIDDEN,
        expansion_factor=4,
        decoder_unit_norm=True,
        top_k=8,
        jumprelu_initial_threshold=1e-3,
        jumprelu_bandwidth=1e-3,
        jumprelu_initial_l0=12 if family == "jumprelu" else None,
    )
    sae.load_state_dict(_prefixed(inputs, f"{family}__{norm_id}/sae."))
    sae.train(False)
    stored = _prefixed(inputs, f"{family}__{norm_id}/normalizer.")
    state: dict[str, object] = {
        "config": NormalizerConfig(type=norm_id).as_dict(),  # type: ignore[arg-type]
        "mean": stored.get("mean"),
        "scale": stored.get("scale"),
        "raw_mean": stored.get("raw_mean"),
        "raw_std": stored.get("raw_std"),
        "n_samples": 256,
    }
    normalizer = ActivationNormalizer.from_state_dict(state)
    return CheckpointBundle(sae=sae, normalizer=normalizer, metadata={}, optimizer_state=None, trainer_state={})


def _compact_protocol(golden: GoldenStore, case: GoldenCase, tmp: Path, _request: pytest.FixtureRequest) -> None:
    config = _load_config("common10.yaml")
    json_inputs = case.inputs("inputs.json")
    tensors = case.inputs("inputs.safetensors")
    resource = _write_resource_root(tmp / "resources", json_inputs["anchors"])
    items = runner.evaluation_items(config, "sana")
    anchor_items = runner.anchor_items(config, resource)
    units = [
        runner.Unit(family=family, unit_id=f"{family}_unit_{index:02d}")
        for family in ("sana", "nitro")
        for index in range(15)
    ]
    styles = runner.target_styles(config)
    rule_params = case.params["rules"]
    reference_styles = tuple(rule_params["styles"])
    assert reference_styles == styles[:4]
    payload = {"items": json_inputs["anchor_items"], "activations": tensors["anchor_activations"]}
    assert [runner.PromptItem(**item) for item in payload["items"]] == [
        item for item in anchor_items if item.style in reference_styles
    ]
    anchor_path = tmp / "anchors.pt"
    torch.save(payload, anchor_path)
    activations = tensors["anchor_activations"].reshape(-1, HIDDEN).float()
    rules: dict[str, Any] = {}
    outputs: dict[str, torch.Tensor] = {}
    for family in FAMILIES:
        for norm_id in TOY_NORMALIZATIONS:
            key = f"{family}__{norm_id}"
            bundle = _toy_bundle(tensors, family, norm_id)
            with torch.no_grad():
                x_model = (
                    activations
                    if uses_raw_activation_space(bundle.normalizer.config.type)
                    else bundle.normalizer.transform(activations)
                )
                outputs[f"{key}/_sae_activations"] = runner.sae_activations(bundle.sae, x_model)
                outputs[f"{key}/forward_acts"] = bundle.sae(x_model).acts
            selected = runner.select_feature_rules(
                bundle,
                anchor_path,
                reference_styles,
                device="cpu",
                count=int(rule_params["count"]),
                multiplier=float(rule_params["multiplier"]),
                chunk_tokens=int(rule_params["chunk_tokens"]),
            )
            rules[key] = {style: rule.__dict__ for style, rule in selected.items()}
    golden.check(case, outputs, file="outputs.safetensors")
    actual = {
        "evaluation_items": items,
        "anchor_items": anchor_items,
        "target_styles": styles,
        "feature_reference_styles": runner.feature_reference_styles(config),
        "mismatched": {style: runner.mismatched_style(style, styles) for style in styles},
        "requested_styles": runner.requested_styles(styles, ["Watercolor", "Mosaic"]),
        "campaign_counts": runner.campaign_counts(config, units),
        "image_paths": [
            runner.image_path(Path("root"), "sana", items[0], 188).as_posix(),
            runner.image_path(
                Path("root"), "sana", items[-1], 288, unit_id="u", target_style="Mosaic", condition="mismatched"
            ).as_posix(),
        ],
        "feature_rules": rules,
    }
    # feature_rules are float64 means of float32 SAE codes; the manifest compares their values within the
    # float32 tolerance and the selected feature ids exactly.
    golden.check(case, actual, file="outputs.json")


def _fake_predictions(rows: Any, _style: Any, _object: Any, *, device: str, batch_size: int) -> list[dict[str, Any]]:
    """The generator's deterministic stand-in for the two classifiers (case parameter ``predictions``)."""
    del device, batch_size
    predictions = []
    for item, seed, path in rows:
        code = int(hashlib.sha256(f"{path.as_posix()}|{seed}".encode()).hexdigest()[:8], 16)
        wrong_style = UNLEARNCANVAS_CLASSIFIER_STYLES[code % len(UNLEARNCANVAS_CLASSIFIER_STYLES)]
        predictions.append(
            {
                "prompt_id": item.prompt_id,
                "seed": seed,
                "path": str(path),
                "kind": item.kind,
                "expected_style": item.style,
                "expected_object": item.object_name,
                "style_prediction": item.style if code % 4 else wrong_style,
                "object_prediction": item.object_name if code % 5 else "Sea",
                "style_true_probability": None if item.style is None else ((code >> 8) % 1000) / 1000.0,
                "object_true_probability": ((code >> 12) % 1000) / 1000.0,
            }
        )
    return predictions


def _evaluate_full(golden: GoldenStore, case: GoldenCase, tmp: Path, _request: pytest.FixtureRequest) -> None:
    config = _load_config("common10.yaml")
    units = runner.load_units(case.path("inputs/units.yaml"))
    metrics = tmp / "metrics"
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(runner, "load_classifiers", lambda *_args: (None, None))
        patch.setattr(runner, "predict_images", _fake_predictions)
        with pytest.warns(RuntimeWarning):  # unit-summary rows of units outside the shard average nothing
            status = runner.evaluate_full(
                config,
                units,
                output="root",
                style_classifier="unused",
                object_classifier="unused",
                metrics_output=metrics,
                model=str(case.params["model"]),
                device="cpu",
                batch_size=16,
                unit_ids=list(case.params["unit_ids"]),
                requested_target_styles=list(case.params["target_styles"]),
            )
    assert status == 0

    def read(name: str) -> list[dict[str, str]]:
        return read_csv(metrics / name)

    golden.check(
        case,
        {
            "summary": read("summary.csv"),
            "unit_summary": read("unit_summary.csv"),
            "prediction_rows": len(read("predictions.csv")),
        },
    )


def _classifier_samples(golden: GoldenStore, case: GoldenCase, tmp: Path, _request: pytest.FixtureRequest) -> None:
    config = _load_config("classifier.yaml")
    anchors = {
        name: [
            f"A photo of {name.lower()} number {index}." if index % 3 else f"  {name} scene {index}  "
            for index in range(20)
        ]
        for name in UNLEARNCANVAS_OBJECTS
    }
    resource = _write_resource_root(tmp / "resources", anchors)
    samples = classifier.build_samples(config, resource, "sana")
    golden.check(
        case,
        {
            "count": len(samples),
            "counts": classifier.dataset_counts(config, resource),
            "first": samples[:3],
            "seed_images": [sample for sample in samples if sample.class_name == "Seed_Images"][:2],
            "validation_first": [sample for sample in samples if sample.split == "validation"][:2],
            "sha256": hashlib.sha256(repr([sample.__dict__ for sample in samples]).encode()).hexdigest(),
        },
    )


Runner = Callable[[GoldenStore, GoldenCase, Path, pytest.FixtureRequest], None]
RUNNERS: dict[str, Runner] = {
    "suppression/features/specificity_selection_gating": _features,
    "suppression/prompts/unlearncanvas_builders": _prompt_builders,
    "suppression/prompts/real_anchors_saeuron": _real_anchors,
    "suppression/metrics/unlearncanvas": _metrics,
    "suppression/styles/compact_protocol": _compact_protocol,
    "suppression/styles/evaluate_full_aggregation": _evaluate_full,
    "suppression/classifier/classifier_samples": _classifier_samples,
}


def test_every_suppression_case_has_a_runner(golden: GoldenStore) -> None:
    assert set(golden.ids("suppression/")) == EXPECTED_CASES == set(RUNNERS)


@pytest.mark.parametrize("case_id", sorted(EXPECTED_CASES))
def test_suppression_case(golden: GoldenStore, case_id: str, tmp_path: Path, request: pytest.FixtureRequest) -> None:
    RUNNERS[case_id](golden, golden.case(case_id), tmp_path, request)
