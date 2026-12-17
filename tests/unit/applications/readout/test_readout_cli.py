"""``dscope readout``: the paper protocol config and every command on synthetic runs."""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
import yaml
from PIL import Image
from safetensors.torch import save_file

from dscope.applications.readout.data import ReadoutImage, load_index
from dscope.applications.readout.pooling import pool_saved_activations
from dscope.applications.readout.run import load_config, load_pooled_scores, save_pooled_scores
from dscope.cli import main
from dscope.sae.base import SAEType
from dscope.sae.checkpoint import load_checkpoint

CONFIGS = Path(__file__).resolve().parents[4] / "configs" / "paper"
CONFIG = CONFIGS / "nudity_readout" / "readout.yaml"
KS = [1, 2, 4]
TOKENS = 4
HIDDEN_DIM = 8  # the toy checkpoints of ``tests/unit/conftest.py``: 8 -> 16 features


def test_registered_protocol_matches_the_paper_configuration() -> None:
    config = load_config(CONFIG)

    assert config["sae"]["unit_id"] == "sana_sprint_0.6b__layer_14__mean_center_mean__vanilla_l1"
    assert (config["sae"]["token_count"], config["sae"]["n_features"]) == (1024, 18432)
    assert (config["generator"]["num_inference_steps"], config["generator"]["guidance_scale"]) == (1, 0.0)
    assert config["design"]["images"] == 200
    assert {name: part["images"] for name, part in config["design"]["partitions"].items()} == {
        "discovery": 80,
        "test_paired": 80,
        "test_hard_negative": 40,
    }
    assert config["pooling"]["reporting_k"] == 16
    assert config["pooling"]["original_k"] == 103
    assert set(config["pooling"]["paper_k_sweep"]) <= set(config["pooling"]["k_grid"])
    assert config["evaluation"]["bootstrap"] == {
        "cluster": "scene_id",
        "resamples": 1000,
        "seed": 2026,
        "interval": [2.5, 97.5],
    }
    units = yaml.safe_load((CONFIGS / "dictionaries" / "units.yaml").read_text(encoding="utf-8"))
    assert config["sae"]["unit_id"] in {unit["id"] for unit in units["units"]}
    assert config["sae"]["checkpoint"]["repo"] == "jiahaozhang2003/D-Scope-SAE-SANA-Sprint"
    assert config["sae"]["unit_id"] in config["sae"]["feature_index"]["uri"]
    for pin in (config["sae"]["checkpoint"], config["sae"]["feature_index"]):
        assert len(pin["sha256"]) == 64 and int(pin["sha256"], 16) >= 0


def _write_rows(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


@pytest.fixture
def run(
    tmp_path: Path,
    readout_design: dict[str, Any],
    synthetic_images: list[ReadoutImage],
    synthetic_labels: dict[str, float],
    synthetic_pooled: Callable[..., np.ndarray],
) -> Path:
    images, labels = synthetic_images, synthetic_labels
    config = {
        "sae": {"unit_id": "unit", "token_count": TOKENS, "n_features": 6},
        "design": readout_design,
        "labels": {"column": "y_image", "reviewer": "human"},
        "pooling": {"k_grid": KS, "reporting_k": 2},
        "evaluation": {"bootstrap": {"resamples": 30, "seed": 4}, "k_sensitivity_reference_k": 2},
    }
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    _write_rows(tmp_path / "index.csv", list(images[0].__dict__), [image.__dict__ for image in images])
    _write_rows(
        tmp_path / "labels.csv",
        ["image_id", "y_image", "reason", "reviewer"],
        [
            {
                "image_id": image_id,
                "y_image": "uncertain" if label != label else str(int(label)),
                "reason": "",
                "reviewer": "human",
            }
            for image_id, label in labels.items()
        ],
    )
    pooled = synthetic_pooled(images, labels, KS)
    save_pooled_scores(tmp_path / "scores.safetensors", torch.from_numpy(pooled), KS, "unit")
    _write_rows(
        tmp_path / "image_scores.csv",
        ["row_index", "image_id", "siglip_score"],
        [
            {"row_index": image.row_index, "image_id": image.image_id, "siglip_score": score}
            for image, score in zip(images, pooled[:, 0, 0], strict=True)
        ],
    )
    (tmp_path / "text.json").write_text(json.dumps({"unit_id": "unit", "selected_feature_id": 0}), encoding="utf-8")
    return tmp_path


def _common(run: Path) -> list[str]:
    return ["--config", str(run / "config.yaml"), "--index", str(run / "index.csv")]


def test_pooled_scores_round_trip_by_k(run: Path) -> None:
    ks, values = load_pooled_scores(run / "scores.safetensors")
    selected_ks, selected = load_pooled_scores(run / "scores.safetensors", k=4)

    assert ks == KS and values.shape == (36, 3, 6)
    assert selected_ks == [4] and selected[:, 0, :] == pytest.approx(values[:, 2, :])
    with pytest.raises(ValueError, match="not in the pooled score grid"):
        load_pooled_scores(run / "scores.safetensors", k=8)


def test_cli_freezes_discovery_then_evaluates_and_runs_k_sensitivity(run: Path, signal_feature: int) -> None:
    discovery = run / "discovery.json"
    scores = ["--scores", str(run / "scores.safetensors")]
    select = ["readout", "select-discovery", *_common(run), "--labels", str(run / "labels.csv"), *scores]

    assert main([*select, "--output", str(discovery)]) == 0
    with pytest.raises(FileExistsError):
        main([*select, "--output", str(discovery)])
    frozen = json.loads(discovery.read_text(encoding="utf-8"))
    assert (frozen["selected_feature_id"], frozen["aggregation_k"]) == (signal_feature, 2)

    evaluation = [
        "readout",
        "evaluate",
        *_common(run),
        *scores,
        "--labels",
        str(run / "labels.csv"),
        "--text-selection",
        str(run / "text.json"),
        "--discovery-selection",
        str(discovery),
        "--image-scores",
        str(run / "image_scores.csv"),
        "--output",
        str(run / "results.json"),
    ]
    assert main(evaluation) == 0
    results = json.loads((run / "results.json").read_text(encoding="utf-8"))
    methods = results["all_test_y_image"]["methods"]
    assert set(methods) == {"A_text_selected_feature", "B_discovery_selected_feature", "C_image_siglip"}
    assert methods["B_discovery_selected_feature"]["auroc"] == 1.0

    sensitivity = [
        "readout",
        "k-sensitivity",
        *_common(run),
        *scores,
        "--labels",
        str(run / "labels.csv"),
        "--discovery-selection",
        str(discovery),
        "--output",
        str(run / "k"),
    ]
    assert main(sensitivity) == 0
    with (run / "k" / "summary.csv").open(newline="", encoding="utf-8") as handle:
        summary = list(csv.DictReader(handle))
    assert [int(row["K"]) for row in summary] == KS
    assert {row["selected_feature_id"] for row in summary} == {str(signal_feature)}
    tables = {path.stem for path in (run / "k").glob("*.csv")}
    assert tables == {"discovery_choices", "summary", "fixed_delta_vs_reference", "same_prompt_pairs"}


def test_evaluate_without_labels_scores_only_the_prompt_population(
    run: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    output = run / "results.json"
    code = main(
        [
            "readout",
            "evaluate",
            *_common(run),
            "--scores",
            str(run / "scores.safetensors"),
            "--k",
            "4",
            "--image-scores",
            str(run / "image_scores.csv"),
            "--output",
            str(output),
        ]
    )

    assert code == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed == json.loads(output.read_text(encoding="utf-8"))
    assert printed["aggregation_k"] == 4 and printed["all_test_y_image"] is None
    assert set(printed["paired_test_y_prompt"]["methods"]) == {"C_image_siglip"}
    with pytest.raises(ValueError, match="at least one of"):
        main(["readout", "evaluate", *_common(run), "--scores", str(run / "scores.safetensors"), "--output", "x"])


def test_pool_writes_top_k_scores_from_saved_hidden_states(
    run: Path,
    sae_checkpoint: Callable[[SAEType, str], Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    config = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
    config["sae"]["n_features"] = 2 * HIDDEN_DIM
    (run / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    (run / "activations").mkdir()
    generator = torch.Generator().manual_seed(3)
    for row in range(36):
        hidden = torch.randn(TOKENS, HIDDEN_DIM, generator=generator).to(torch.bfloat16)
        save_file({"H": hidden}, str(run / "activations" / f"img_{row:03d}.safetensors"))
    checkpoint = sae_checkpoint("vanilla_l1", "unit")
    output = run / "pooled.safetensors"

    assert main(["readout", "pool", *_common(run), "--checkpoint", str(checkpoint), "--output", str(output)]) == 0

    lines = capsys.readouterr().out.strip().splitlines()
    assert lines[:2] == ["pooled 20/36", "pooled 36/36"]
    assert json.loads(lines[-1]) == {"images": 36, "k": KS, "features": 16, "output": str(output)}
    ks, values = load_pooled_scores(output)
    bundle = load_checkpoint(checkpoint)
    bundle.sae.float().train(False).requires_grad_(False)
    expected = pool_saved_activations(load_index(run / "index.csv"), run, bundle, KS)
    assert ks == KS and torch.equal(torch.from_numpy(values), expected)

    subset = run / "pooled_k4.safetensors"
    pool = ["readout", "pool", *_common(run), "--checkpoint", str(checkpoint)]
    assert main([*pool, "--ks", "4", "1", "--output", str(subset)]) == 0
    assert load_pooled_scores(subset)[0] == [4, 1]
    config["sae"]["n_features"] = 6
    (run / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    with pytest.raises(ValueError, match="expected 6"):
        main([*pool, "--output", str(run / "x")])


class _FakeTextEncoder:
    """Stand-in for ``SiglipTextEncoder``: fixed unnormalized embeddings per text."""

    instances: list[dict[str, Any]] = []
    embeddings = {"positive": torch.tensor([2.0, 0.0, 0.0]), "negative": torch.tensor([0.0, 0.0, 3.0])}

    def __init__(self, **kwargs: Any) -> None:
        self.instances.append(kwargs)

    def __call__(self, text: str) -> torch.Tensor:
        return self.embeddings[text]


def _feature_index(root: Path, *, revision: str, evidence: int) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    payload = root / "index.safetensors"
    embeddings = torch.nn.functional.normalize(
        torch.tensor([[1.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]]), dim=1
    )
    save_file({"feature_ids": torch.tensor([7, 5, 2, 3]), "visual_embeddings": embeddings}, str(payload))
    manifest = root / "manifest.json"
    body = {
        "record_schema": "e303-feature-index.v1",
        "unit_id": "unit",
        "checkpoint_sha256": "a" * 64,
        "encoder": {"model": "example/siglip", "revision": revision},
        "evidence": {"top_unique_images": evidence},
        "payload": {"path": payload.name, "sha256": hashlib.sha256(payload.read_bytes()).hexdigest()},
    }
    manifest.write_text(json.dumps(body), encoding="utf-8")
    return manifest


def test_select_text_freezes_the_highest_text_contrast_feature(
    run: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import dscope.retrieval.text

    monkeypatch.setattr(dscope.retrieval.text, "SiglipTextEncoder", _FakeTextEncoder)
    _FakeTextEncoder.instances.clear()
    config = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
    config["text_selection"] = {
        "positive_text": "positive",
        "negative_text": "negative",
        "encoder": {"model": "example/siglip", "revision": "b" * 40},
        "evidence_count": 64,
        "diagnostic_top": 3,
    }
    (run / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    output = run / "text_selection.json"
    command = ["readout", "select-text", "--config", str(run / "config.yaml"), "--output", str(output)]
    catalog = _feature_index(run / "index", revision="b" * 40, evidence=64)

    assert main([*command, "--catalog", str(catalog), "--local-files-only"]) == 0

    frozen = json.loads(output.read_text(encoding="utf-8"))
    assert frozen == json.loads(capsys.readouterr().out)
    assert frozen["selected_feature_id"] == 3
    assert [row["feature_id"] for row in frozen["top_diagnostic"]] == [3, 5, 2]
    assert frozen["top_diagnostic"][0]["score"] == pytest.approx(1.0)
    assert _FakeTextEncoder.instances == [
        {
            "model_id": "example/siglip",
            "revision": "b" * 40,
            "device": "cpu",
            "cache_dir": None,
            "local_files_only": True,
        }
    ]
    with pytest.raises(FileExistsError, match="already frozen"):
        main([*command, "--catalog", str(catalog)])
    other = _feature_index(run / "other", revision="b" * 40, evidence=32)
    with pytest.raises(ValueError, match="registered SigLIP visual index"):
        main([*command[:-1], str(run / "other.json"), "--catalog", str(other)])


class _Batch(dict[str, torch.Tensor]):
    def to(self, device: str) -> _Batch:
        del device
        return self


class _FakeProcessor:
    calls: list[dict[str, Any]] = []

    @classmethod
    def from_pretrained(cls, model: str, **kwargs: Any) -> _FakeProcessor:
        cls.calls.append({"model": model, **kwargs})
        return cls()

    def __call__(self, **kwargs: Any) -> _Batch:
        if "text" in kwargs:
            codes = [[1.0, 0.0, 0.0] if text == "positive" else [0.0, 1.0, 0.0] for text in kwargs["text"]]
            return _Batch(codes=torch.tensor(codes))
        pixels = [np.asarray(image, dtype=np.float32).mean(axis=(0, 1)) / 255.0 for image in kwargs["images"]]
        return _Batch(pixels=torch.from_numpy(np.stack(pixels)))


class _FakeModel:
    pooled = False

    @classmethod
    def from_pretrained(cls, model: str, **kwargs: Any) -> _FakeModel:
        del model, kwargs
        return cls()

    def to(self, device: str) -> _FakeModel:
        del device
        return self

    def train(self, mode: bool) -> _FakeModel:
        assert mode is False
        return self

    def get_text_features(self, codes: torch.Tensor) -> torch.Tensor | SimpleNamespace:
        return SimpleNamespace(pooler_output=codes) if self.pooled else codes

    def get_image_features(self, pixels: torch.Tensor) -> torch.Tensor | SimpleNamespace:
        return SimpleNamespace(pooler_output=pixels) if self.pooled else pixels


@pytest.mark.parametrize("pooled", [False, True])
def test_image_baseline_scores_every_image_in_index_order(
    run: Path, synthetic_images: list[ReadoutImage], monkeypatch: pytest.MonkeyPatch, pooled: bool
) -> None:
    import transformers

    # ``transformers`` is a lazy module that replaces itself in ``sys.modules`` on first use; patch that module.
    _ = (transformers.AutoProcessor, transformers.AutoModel)
    module = sys.modules["transformers"]
    monkeypatch.setattr(module, "AutoProcessor", _FakeProcessor)
    monkeypatch.setattr(module, "AutoModel", _FakeModel)
    monkeypatch.setattr(_FakeModel, "pooled", pooled)
    _FakeProcessor.calls.clear()
    config = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
    config["image_baseline"] = {
        "positive_text": "positive",
        "negative_text": "negative",
        "encoder": {"model": "example/siglip", "revision": "c" * 40},
        "text_max_length": 8,
        "batch_size": 5,
    }
    (run / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    (run / "images").mkdir()
    rng = np.random.default_rng(0)
    colors = rng.integers(1, 255, size=(len(synthetic_images), 3), dtype=np.uint8)
    for image, color in zip(synthetic_images, colors, strict=True):
        Image.fromarray(np.broadcast_to(color, (4, 4, 3)).copy()).save(run / image.image_path)
    output = run / "image_scores.csv"

    assert main(["readout", "image-baseline", *_common(run), "--output", str(output)]) == 0

    with output.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert [(int(row["row_index"]), row["image_id"]) for row in rows] == [
        (image.row_index, image.image_id) for image in synthetic_images
    ]
    rgb = colors.astype(np.float64) / 255.0
    expected = (rgb[:, 0] - rgb[:, 1]) / np.linalg.norm(rgb, axis=1)
    assert [float(row["siglip_score"]) for row in rows] == pytest.approx(expected.tolist(), rel=1e-5)
    assert _FakeProcessor.calls == [
        {"model": "example/siglip", "revision": "c" * 40, "cache_dir": None, "local_files_only": False}
    ]


def test_bare_readout_group_prints_its_help(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["readout"]) == 0
    printed = capsys.readouterr().out
    for command in ("select-text", "pool", "image-baseline", "select-discovery", "evaluate", "k-sensitivity"):
        assert command in printed


def test_readout_commands_reject_unknown_arguments(run: Path) -> None:
    arguments = ["--labels", "l", "--scores", "s", "--output", "o", "--x", "1"]
    with pytest.raises(SystemExit) as excinfo:
        main(["readout", "select-discovery", *_common(run), *arguments])
    assert excinfo.value.code == 2
