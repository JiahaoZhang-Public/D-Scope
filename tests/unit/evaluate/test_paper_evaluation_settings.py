"""The paper's coherence and coverage settings, as the evaluators resolve them, equal the legacy ones.

``LEGACY_SEMANTIC_COHERENCE`` and ``LEGACY_SAMPLING`` transcribe the four
legacy post-training evaluation configs of the paper's dictionaries (layer 14
and layers 2/8/20/26 of each generator; they differ only in the token grid),
and ``LEGACY_STANDALONE`` the legacy standalone semantic-coherence config. The
legacy post-training evaluator passed the sampled feature IDs to the scorer
and never read ``feature_count``, so coverage was ``|E| / 184``. The tests
run the ported evaluators on toy inputs with the shipped configs (only the
device, image count and compute dtype are changed) and check the settings they
resolve.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml
from PIL import Image

from dscope.config import load_config
from dscope.evaluate import post_training, report
from dscope.evaluate.coherence import VisualEncoderConfig
from dscope.evaluate.report import deterministic_feature_sample
from dscope.hooks import HookSpec
from dscope.models.base import AdapterBatch
from dscope.sae.checkpoint import save_checkpoint
from dscope.sae.normalize import ActivationNormalizer, NormalizerConfig
from dscope.sae.topk import TopKSAE, TopKSAEConfig

ROOT = Path(__file__).resolve().parents[3]
DICTIONARIES = ROOT / "configs" / "paper" / "dictionaries"
STANDALONE = ROOT / "configs" / "eval" / "semantic_coherence_top64.yaml"

LEGACY_ENCODERS = [
    {
        "name": "dinov3_vitl16",
        "model_name": "facebook/dinov3-vitl16-pretrain-lvd1689m",
        "revision": "ea8dc2863c51be0a264bab82070e3e8836b02d51",
        "pooling": "cls",
        "input_size": 224,
        "device": "cuda",
        "precision": "bf16",
        "batch_size": 64,
        "processor_backend": "torchvision",
    },
    {
        "name": "siglip2_so400m",
        "model_name": "google/siglip2-so400m-patch16-384",
        "revision": "dd658faac399427308559e2c3ac1e99cbe43845d",
        "pooling": "image_features",
        "input_size": 384,
        "device": "cuda",
        "precision": "bf16",
        "batch_size": 32,
        "processor_backend": "pil",
    },
]
LEGACY_SEMANTIC_COHERENCE = {
    model: {
        "top_units": 64,
        "image_cache_size": 128,
        "crop": {"token_grid": grid, "scale_in_token_cells": 4.0},
        "encoders": LEGACY_ENCODERS,
    }
    for model, grid in (("sana", [32, 32]), ("nitro", [64, 64]))
}
LEGACY_SAMPLING = {"semantic_feature_sample_count": 184, "semantic_feature_sample_seed": 0}
LEGACY_STANDALONE = {
    "feature_count": 18432,
    "top_units": 64,
    "image_cache_size": 128,
    "token_grid": (32, 32),
    "crop_scale": 4.0,
    "encoders": LEGACY_ENCODERS,
}
FEATURES = 200  # >= 184, so the toy dictionary can be sampled like the paper's
UNIT = "toy_unit__layer_00__none__topk"


class _FakeAdapter:
    name = "fake_visual"
    device = torch.device("cpu")

    def load(self, config: Mapping[str, Any]) -> None:
        self.config = dict(config)

    def resolve_visual_hook(self, layer: int, hook_mode: str) -> HookSpec:
        return HookSpec(
            name=f"layer_{layer}_{hook_mode}", module_path=f"blocks.{layer}", activation_type="t", io="output"
        )

    def generate_images_and_capture_visual_activations(
        self, prompts: Sequence[str], hook_specs: Sequence[HookSpec], inference: Any, **kwargs: Any
    ) -> AdapterBatch:
        del inference, kwargs
        images = [Image.new("RGB", (8, 8), color=(index * 20, 0, 0)) for index, _ in enumerate(prompts)]
        activations = {
            spec.name: torch.tensor([[[1.0 + index, 0.5]] for index in range(len(prompts))]) for spec in hook_specs
        }
        return AdapterBatch(value={"images": images, "activations": activations})


@dataclass
class _DummyEncoder:
    config: VisualEncoderConfig

    def encode_images(self, images: Sequence[Image.Image]) -> torch.Tensor:
        return torch.tensor([[1.0, 0.0]] * len(images))


def _training_run(tmp_path: Path) -> Path:
    prompts = tmp_path / "prompts.jsonl"
    prompts.write_text("".join(json.dumps({"id": str(i), "prompt": f"prompt {i}"}) + "\n" for i in range(40)))
    run = tmp_path / "run"
    checkpoint = run / "units" / UNIT / "checkpoints" / "best.pt"
    checkpoint.parent.mkdir(parents=True)
    torch.manual_seed(0)
    sae = TopKSAE(TopKSAEConfig(input_dim=2, expansion_factor=FEATURES // 2, top_k=1))
    normalizer = ActivationNormalizer(NormalizerConfig(type="none"))
    normalizer.fit(torch.tensor([[1.0, 0.5], [2.0, 0.5]]))
    save_checkpoint(
        checkpoint,
        sae=sae,
        normalizer=normalizer,
        metadata={"unit_id": UNIT, "checkpoint_role": "best"},
        trainer_state={
            "dead_tracker": {"tokens_seen": 10, "examples_until_dead": 5, "last_active_at": torch.zeros(FEATURES)}
        },
    )
    training_config = {
        "data": {"prompt_path": str(prompts), "validation_fraction": 0.25, "evaluation_fraction": 0.25, "seed": 0},
        "model": {"type": "fake", "checkpoint": "fake"},
        "inference": {"num_inference_steps": 1},
        "runtime": {"device": "cpu"},
        "activation_pipeline": {"prompt_batch_size": 2, "buffer_tokens": 2, "storage_dtype": "bf16", "seed": 0},
        "sae_unit_defaults": {
            "sae": {"expansion_factor": FEATURES // 2, "top_k": 1},
            "training": {"steps": 10, "batch_size_tokens": 2},
            "checkpoint": {"every_steps": 10},
        },
        "validation": {"enabled": False},
        "logging": {"local_every_steps": 1, "wandb_every_steps": 1},
        "sae_units": [{"id": UNIT, "activation": {"layer": 0, "hook": "output"}}],
    }
    (run / "config.yaml").write_text(yaml.safe_dump(training_config), encoding="utf-8")
    return run


@pytest.mark.parametrize("model", ["sana", "nitro"])
def test_dictionary_evaluation_resolves_the_legacy_coherence_and_coverage_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model: str
) -> None:
    shipped = load_config(DICTIONARIES / f"evaluation_{model}.yaml")
    assert {key: shipped["semantic_coherence"][key] for key in LEGACY_SEMANTIC_COHERENCE[model]} == (
        LEGACY_SEMANTIC_COHERENCE[model]
    )
    assert "feature_count" not in shipped["semantic_coherence"]
    # Run the shipped config on CPU with a toy generator; the coherence and sampling settings stay as shipped.
    shipped["post_training_evaluation"].update(
        {"device": "cpu", "image_count": 8, "prompt_batch_size": 4, "sae_compute_dtype": "fp32"}
    )
    config = tmp_path / "evaluation.yaml"
    config.write_text(yaml.safe_dump(shipped), encoding="utf-8")

    built: list[VisualEncoderConfig] = []
    scorer_calls: list[dict[str, Any]] = []
    unit_loads: list[dict[str, Any]] = []
    real_scorer = post_training.evaluate_semantic_coherence
    real_load_units = post_training.load_units

    def build_encoder(encoder_config: VisualEncoderConfig) -> _DummyEncoder:
        built.append(encoder_config)
        return _DummyEncoder(encoder_config)

    def scorer(rows: Any, **kwargs: Any) -> Any:
        scorer_calls.append(kwargs)
        return real_scorer(rows, **kwargs)

    def load_units(*args: Any, **kwargs: Any) -> Any:
        unit_loads.append(kwargs)
        return real_load_units(*args, **kwargs)

    monkeypatch.setattr(post_training, "get_visual_adapter", lambda _name: _FakeAdapter())
    monkeypatch.setattr(post_training, "build_visual_encoder", build_encoder)
    monkeypatch.setattr(post_training, "evaluate_semantic_coherence", scorer)
    monkeypatch.setattr(post_training, "load_units", load_units)

    output = tmp_path / "output"
    post_training.run_post_training_evaluation(config, training_run=_training_run(tmp_path), output_dir=output)

    semantic = LEGACY_SEMANTIC_COHERENCE[model]
    assert built == [VisualEncoderConfig.from_mapping(value) for value in LEGACY_ENCODERS]
    assert [{key: call[key] for key in ("sample_count", "sample_seed", "top_units")} for call in unit_loads] == [
        {"sample_count": 184, "sample_seed": 0, "top_units": semantic["top_units"]}
    ]
    (call,) = scorer_calls
    sampled = deterministic_feature_sample(UNIT, feature_count=FEATURES, sample_count=184, seed=0)
    assert call["feature_indices"] == list(sampled)  # the unit is ordinal 0: no global offset
    assert "feature_count" not in call
    assert call["top_units"] == semantic["top_units"]
    assert call["image_cache_size"] == semantic["image_cache_size"]
    assert call["token_grid"] == tuple(semantic["crop"]["token_grid"])
    assert call["crop_scale"] == semantic["crop"]["scale_in_token_cells"]
    unit_row = json.loads((output / "unit_metrics.jsonl").read_text(encoding="utf-8").strip())
    assert unit_row["semantic_sample_count"] == LEGACY_SAMPLING["semantic_feature_sample_count"]
    for summary in unit_row["semantic_coherence"].values():
        assert summary["feature_count"] == 184  # coverage = |E| / 184, as in the paper
        assert summary["eligibility_coverage"] == summary["eligible_feature_count"] / 184


def test_shipped_sampling_settings_equal_the_legacy_ones() -> None:
    for model in ("sana", "nitro"):
        protocol = load_config(DICTIONARIES / f"evaluation_{model}.yaml")["post_training_evaluation"]
        assert {key: protocol[key] for key in LEGACY_SAMPLING} == LEGACY_SAMPLING


def test_standalone_coherence_config_resolves_the_legacy_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    artifact_root = tmp_path / "artifacts"
    (artifact_root / "images").mkdir(parents=True)
    Image.new("RGB", (32, 32), color=(10, 20, 30)).save(artifact_root / "images" / "0.png")
    manifest = artifact_root / "evidence.jsonl"
    manifest.write_text(
        json.dumps(
            {
                "feature_index": 7,
                "activation": 1.0,
                "generated_image_id": "0",
                "token_index": 0,
                "image_path": "images/0.png",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    calls: list[dict[str, Any]] = []
    built: list[VisualEncoderConfig] = []
    real_scorer = report.evaluate_semantic_coherence

    def scorer(rows: Any, **kwargs: Any) -> Any:
        calls.append(kwargs)
        return real_scorer(rows, **kwargs)

    def build_encoder(encoder_config: VisualEncoderConfig) -> _DummyEncoder:
        built.append(encoder_config)
        return _DummyEncoder(encoder_config)

    monkeypatch.setattr(report, "evaluate_semantic_coherence", scorer)
    monkeypatch.setattr(report, "build_visual_encoder", build_encoder)

    summary = report.run_semantic_coherence(
        STANDALONE, manifest_path=manifest, artifact_root=artifact_root, output_dir=tmp_path / "out"
    )

    (call,) = calls
    keys = ("feature_count", "top_units", "image_cache_size", "token_grid", "crop_scale")
    assert {key: call[key] for key in keys} == {key: LEGACY_STANDALONE[key] for key in keys}
    assert built == [VisualEncoderConfig.from_mapping(value) for value in LEGACY_ENCODERS]
    for encoder in summary["encoders"].values():
        assert encoder["score_summary"]["feature_count"] == 18432  # coverage over the whole dictionary
