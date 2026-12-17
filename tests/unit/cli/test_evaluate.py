"""``dscope evaluate dictionary``, ``dscope evaluate coherence`` and ``dscope evaluate checkpoint``."""

from __future__ import annotations

import hashlib
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml
from PIL import Image

from dscope.cli import main
from dscope.evaluate import post_training, report
from dscope.evaluate.coherence import VisualEncoderConfig
from dscope.hooks import HookSpec
from dscope.models.base import AdapterBatch
from dscope.sae.checkpoint import save_checkpoint
from dscope.sae.normalize import ActivationNormalizer, NormalizerConfig
from dscope.sae.topk import TopKSAE, TopKSAEConfig


class _FakeAdapter:
    name = "fake_visual"
    device = torch.device("cpu")

    def load(self, config: Mapping[str, Any]) -> None:
        self.config = dict(config)

    def resolve_visual_hook(self, layer: int, hook_mode: str) -> HookSpec:
        return HookSpec(
            name=f"layer_{layer}_{hook_mode}",
            module_path=f"blocks.{layer}",
            activation_type="test",
            io="output",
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


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _dummy_encoder_mapping(processor_backend: str) -> dict[str, Any]:
    return {
        "name": "dummy",
        "model_name": "example/dummy",
        "revision": "a" * 40,
        "pooling": "cls",
        "input_size": 8,
        "device": "cpu",
        "precision": "fp32",
        "batch_size": 2,
        "processor_backend": processor_backend,
    }


def test_root_help_lists_evaluate(capsys: pytest.CaptureFixture[str]) -> None:
    assert main([]) == 0
    assert "evaluate" in capsys.readouterr().out


def test_bare_evaluate_group_prints_its_help(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["evaluate"]) == 0
    output = capsys.readouterr().out
    assert "usage: dscope evaluate" in output
    for command in ("dictionary", "coherence", "checkpoint"):
        assert command in output


def test_evaluate_commands_reject_config_overrides(tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as excinfo:
        main(["evaluate", "checkpoint", "--sae", str(tmp_path / "x.pt"), "--train.lr", "1"])
    assert excinfo.value.code == 2


def test_post_training_evaluation_reuses_one_stream_for_checkpoint_collection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    prompts = tmp_path / "prompts.jsonl"
    prompts.write_text(
        "".join(json.dumps({"id": str(index), "prompt": f"prompt {index}"}) + "\n" for index in range(20)),
        encoding="utf-8",
    )
    run_dir = tmp_path / "run"
    unit_id = "layer_00_output_none"
    checkpoint = run_dir / "units" / unit_id / "checkpoints" / "best.pt"
    checkpoint.parent.mkdir(parents=True)

    sae = TopKSAE(TopKSAEConfig(input_dim=2, expansion_factor=2, top_k=1))
    with torch.no_grad():
        sae.encoder.weight.fill_(1.0)
        sae.encoder.bias.copy_(torch.tensor([4.0, 3.0, 2.0, 1.0]))
    normalizer = ActivationNormalizer(NormalizerConfig(type="none"))
    normalizer.fit(torch.tensor([[1.0, 0.5], [2.0, 0.5]]))
    save_checkpoint(
        checkpoint,
        sae=sae,
        normalizer=normalizer,
        metadata={
            "unit_id": unit_id,
            "checkpoint_role": "best",
            "selection": {
                "best_step": 10,
                "best_validation_mse": 0.1,
                "best_validation_explained_variance": 0.9,
            },
        },
        trainer_state={
            "dead_tracker": {
                "tokens_seen": 100,
                "examples_until_dead": 20,
                "last_active_at": torch.tensor([100, 100, 0, 0]),
            }
        },
    )
    training_config = {
        "data": {
            "prompt_path": str(prompts),
            "prompt_sha256": _sha256(prompts),
            "validation_fraction": 0.25,
            "evaluation_fraction": 0.25,
            "seed": 0,
        },
        "model": {"type": "fake", "checkpoint": "fake"},
        "inference": {"num_inference_steps": 1},
        "runtime": {"device": "cpu"},
        "activation_pipeline": {
            "prompt_batch_size": 2,
            "buffer_tokens": 2,
            "storage_dtype": "bf16",
            "shuffle": False,
            "seed": 0,
            "unit_schedule": "sequential",
        },
        "sae_unit_defaults": {
            "sae": {"expansion_factor": 2, "top_k": 1},
            "training": {"steps": 10, "batch_size_tokens": 2},
            "checkpoint": {"every_steps": 10},
        },
        "validation": {"enabled": False},
        "logging": {"local_every_steps": 1, "wandb_every_steps": 1},
        "sae_units": [{"id": unit_id, "activation": {"layer": 0, "hook": "output"}}],
    }
    (run_dir / "config.yaml").write_text(yaml.safe_dump(training_config), encoding="utf-8")

    evaluation_config = {
        "post_training_evaluation": {
            "image_count": 4,
            "prompt_batch_size": 2,
            "generation_seed_offset": 20,
            "device": "cpu",
            "sae_compute_dtype": "fp32",
            "sae_batch_size_tokens": 2,
            "semantic_feature_sample_count": 2,
            "semantic_feature_sample_seed": 0,
            "jpeg_quality": 90,
            "log_every_images": 2,
        },
        "semantic_coherence": {
            "top_units": 2,
            "image_cache_size": 4,
            "crop": {"token_grid": [1, 1], "scale_in_token_cells": 1.0},
            "encoders": [_dummy_encoder_mapping("pil")],
        },
        "wandb": {"enabled": False},
    }
    evaluation_config_path = tmp_path / "evaluation.yaml"
    evaluation_config_path.write_text(yaml.safe_dump(evaluation_config), encoding="utf-8")
    monkeypatch.setattr(post_training, "get_visual_adapter", lambda _: _FakeAdapter())
    monkeypatch.setattr(post_training, "build_visual_encoder", lambda config: _DummyEncoder(config))

    output = tmp_path / "output"
    code = main(
        [
            "evaluate",
            "dictionary",
            "--config",
            str(evaluation_config_path),
            "--training-run",
            str(run_dir),
            "--output-dir",
            str(output),
        ]
    )

    assert code == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["unit_count"] == 1
    assert summary["image_count"] == 4
    assert len(list((output / "images").glob("*.jpg"))) == 4
    unit_row = json.loads((output / "unit_metrics.jsonl").read_text().strip())
    assert unit_row["unit_id"] == unit_id
    assert unit_row["evaluation_tokens"] == 4
    assert len(unit_row["semantic_sample_feature_ids"]) == 2
    score_rows = [json.loads(line) for line in (output / "semantic_feature_scores.jsonl").read_text().splitlines()]
    assert len(score_rows) == 2
    with pytest.raises(FileExistsError, match="refusing to reuse"):
        post_training.run_post_training_evaluation(evaluation_config_path, training_run=run_dir, output_dir=output)


def test_dictionary_evaluation_checks_wandb_before_creating_outputs_or_loading_models(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "wandb", None)

    def no_model(_name: str) -> None:
        pytest.fail("the model was loaded before the W&B check")

    monkeypatch.setattr(post_training, "get_visual_adapter", no_model)
    config = tmp_path / "evaluation.yaml"
    config.write_text(
        yaml.safe_dump({"post_training_evaluation": {"device": "cpu"}, "wandb": {"enabled": True, "mode": "offline"}}),
        encoding="utf-8",
    )
    output = tmp_path / "output"

    with pytest.raises(ImportError, match=r"d-scope\[wandb\]"):
        post_training.run_post_training_evaluation(config, training_run=tmp_path / "run", output_dir=output)
    assert not output.exists()

    # The shipped paper configs do not enable W&B, so they get past the check without the extra.
    paper = Path(__file__).resolve().parents[3] / "configs" / "paper" / "dictionaries" / "evaluation_sana.yaml"
    with pytest.raises(FileNotFoundError):
        post_training.run_post_training_evaluation(paper, training_run=tmp_path / "run", output_dir=tmp_path / "paper")


def test_semantic_coherence_writes_feature_and_summary_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    artifact_root = tmp_path / "artifact"
    image_dir = artifact_root / "images"
    image_dir.mkdir(parents=True)
    manifest = artifact_root / "manifest.jsonl"
    rows = []
    for sample_index in range(2):
        image_path = image_dir / f"{sample_index}.png"
        Image.new("RGB", (8, 8), color=(255, sample_index, 0)).save(image_path)
        rows.append(
            {
                "feature_index": 0,
                "activation": float(2 - sample_index),
                "generated_image_id": str(sample_index),
                "sample_index": sample_index,
                "token_index": sample_index,
                "image_path": str(image_path.relative_to(artifact_root)),
            }
        )
    manifest.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    config_path = tmp_path / "semantic.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "semantic_coherence": {
                    "feature_count": 2,
                    "top_units": 2,
                    "crop": {"token_grid": [2, 2], "scale_in_token_cells": 1.0},
                    "encoders": [_dummy_encoder_mapping("torchvision")],
                }
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(report, "build_visual_encoder", lambda config: _DummyEncoder(config))
    output_dir = tmp_path / "output"

    code = main(
        [
            "evaluate",
            "coherence",
            "--config",
            str(config_path),
            "--manifest",
            str(manifest),
            "--artifact-root",
            str(artifact_root),
            "--output-dir",
            str(output_dir),
        ]
    )

    assert code == 0
    summary = json.loads(capsys.readouterr().out)
    feature_rows = [json.loads(line) for line in (output_dir / "feature_scores.jsonl").read_text().splitlines()]
    persisted_summary = json.loads((output_dir / "summary.json").read_text())
    assert feature_rows[0]["scores"]["dummy"] == 1.0
    assert feature_rows[1]["eligible"] is False
    assert summary["source_manifest_sha256"] == persisted_summary["source_manifest_sha256"]
    assert len(summary["source_manifest_sha256"]) == 64


def test_semantic_coherence_rejects_code_revision_mismatch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config_path = tmp_path / "semantic.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "semantic_coherence": {
                    "source_revisions": {"sae_diffusion": "a" * 40},
                    "crop": {"token_grid": [2, 2], "scale_in_token_cells": 1.0},
                    "encoders": [],
                }
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(report, "git_commit", lambda _path: "b" * 40)

    with pytest.raises(RuntimeError, match="revision mismatch"):
        report.run_semantic_coherence(
            config_path,
            manifest_path=tmp_path / "missing.jsonl",
            artifact_root=tmp_path,
            output_dir=tmp_path / "output",
        )


def test_evaluate_checkpoint_prints_metadata(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    sae = TopKSAE(TopKSAEConfig(input_dim=2, expansion_factor=2, top_k=1))
    normalizer = ActivationNormalizer(NormalizerConfig(type="none"))
    normalizer.fit(torch.zeros(2, 2))
    path = tmp_path / "unit.pt"
    save_checkpoint(path, sae=sae, normalizer=normalizer, metadata={"unit_id": "u"}, trainer_state={"step": 3})

    assert main(["evaluate", "checkpoint", "--sae", str(path)]) == 0
    output = capsys.readouterr().out
    assert "'unit_id': 'u'" in output
    assert "'step': 3" in output
