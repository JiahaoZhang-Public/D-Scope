"""Generator-specific style-classifier dataset plan, evaluation loop and datasets."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from dscope.applications.suppression import classifier, load_config
from dscope.applications.suppression._io import read_csv
from dscope.applications.suppression.prompts import UNLEARNCANVAS_CLASSIFIER_STYLES, UNLEARNCANVAS_OBJECTS

CONFIG = Path(__file__).resolve().parents[4] / "configs" / "paper" / "style_suppression" / "classifier.yaml"


def test_dataset_matches_balanced_unlearncanvas_51_class_grid(unlearncanvas_resources: Path) -> None:
    samples = classifier.build_samples(load_config(CONFIG), unlearncanvas_resources, "sana")

    assert len(samples) == 20_400
    assert len({sample.relative_path for sample in samples}) == 20_400
    assert Counter(sample.class_name for sample in samples) == {name: 400 for name in UNLEARNCANVAS_CLASSIFIER_STYLES}
    assert Counter(sample.split for sample in samples) == {"train": 18_360, "validation": 2_040}


def test_prompt_split_and_seed_pairing_do_not_depend_on_style_or_model(unlearncanvas_resources: Path) -> None:
    config = load_config(CONFIG)
    sana = classifier.build_samples(config, unlearncanvas_resources, "sana")
    nitro = classifier.build_samples(config, unlearncanvas_resources, "nitro")
    first = sana[0]
    same_content = next(
        sample
        for sample in sana
        if sample.class_name == "Cartoon"
        and sample.object_name == first.object_name
        and sample.prompt_index == first.prompt_index
    )
    held_out = next(sample for sample in sana if sample.prompt_index == 19)
    seed_image = next(
        sample
        for sample in sana
        if sample.class_name == "Seed_Images" and sample.object_name == "Architectures" and sample.prompt_index == 1
    )

    assert first.seed == same_content.seed == nitro[0].seed == 304000
    assert first.split == "train"
    assert held_out.split == "validation"
    assert first.prompt.endswith("in Abstractionism style.")
    assert seed_image.prompt == "Gothic cathedral with flying buttresses and stained glass windows."


def test_plan_counts(unlearncanvas_resources: Path) -> None:
    assert classifier.dataset_counts(load_config(CONFIG), unlearncanvas_resources) == {
        "classes": 51,
        "objects": 20,
        "images_per_model": 20_400,
        "train_images_per_model": 18_360,
        "validation_images_per_model": 2_040,
        "images_two_models": 40_800,
    }


def test_official_training_settings_are_frozen() -> None:
    config = load_config(CONFIG)

    assert len(UNLEARNCANVAS_OBJECTS) == 20
    assert UNLEARNCANVAS_CLASSIFIER_STYLES[38] == "Seed_Images"
    assert config["models"]["sana"]["num_inference_steps"] == 2
    assert config["models"]["sana"]["guidance_scale"] == 4.5
    assert config["models"]["nitro"]["num_inference_steps"] == 1
    assert config["models"]["nitro"]["guidance_scale"] == 0.0
    assert config["models"]["nitro"]["timesteps"] == [400]
    assert config["dataset"]["seed_base"] == 304000
    assert config["classifier"]["architecture"] == "vit_large_patch16_224.augreg_in21k"
    assert config["classifier"]["optimizer"] == "adam"
    assert config["classifier"]["learning_rate"] == 1e-5
    assert config["classifier"]["weight_decay"] == 5e-4
    assert config["classifier"]["scheduler"] == "cosine_annealing"
    assert config["classifier"]["epochs"] == 10
    assert config["classifier"]["batch_size"] == 36
    assert config["classifier"]["precision"] == "fp32"
    assert config["classifier"]["seed"] == 304
    assert config["wandb"]["mode"] == "offline"


def test_split_must_leave_validation_prompts(tmp_path: Path) -> None:
    config = load_config(CONFIG)
    config["dataset"]["train_prompts_per_object"] = 20

    with pytest.raises(ValueError, match="train_prompts_per_object"):
        classifier.build_samples(config, tmp_path, "sana")


def test_evaluate_loader_reports_complete_per_class_accuracy() -> None:
    class EvaluationDataset(Dataset[tuple[torch.Tensor, int, str]]):
        def __len__(self) -> int:
            return len(UNLEARNCANVAS_CLASSIFIER_STYLES)

        def __getitem__(self, index: int) -> tuple[torch.Tensor, int, str]:
            return torch.full((3, 1, 1), float(index)), index, f"image-{index}.jpg"

    class PerfectModel(torch.nn.Module):
        def forward(self, images: torch.Tensor) -> torch.Tensor:
            labels = images[:, 0, 0, 0].long()
            logits = torch.zeros(images.shape[0], len(UNLEARNCANVAS_CLASSIFIER_STYLES))
            logits.scatter_(1, labels[:, None], 10.0)
            return logits

    result = classifier.evaluate_loader(PerfectModel(), DataLoader(EvaluationDataset(), batch_size=17), "cpu", "fp32")

    assert result["top1_accuracy"] == 1.0
    assert result["top5_accuracy"] == 1.0
    assert set(result["per_class_accuracy"].values()) == {1.0}


def test_hub_dataset_reads_image_and_label_without_materializing_files() -> None:
    rows = [{"image": Image.new("RGB", (3, 2), "red"), "label": 7}]
    dataset = classifier.HubStyleDataset(rows, lambda image: torch.from_numpy(np.asarray(image).copy()), "train")

    image, label, path = dataset[0]

    assert tuple(image.shape) == (2, 3, 3)
    assert label == 7
    assert path == "hf/train/0"


def test_indexed_dataset_maps_plain_images_to_seed_images(tmp_path: Path) -> None:
    image_path = tmp_path / "plain.jpg"
    Image.new("RGB", (4, 4), "blue").save(image_path)
    rows = [
        {"path": str(image_path), "kind": "plain", "expected_style": ""},
        {"path": str(image_path), "kind": "styled", "expected_style": "Mosaic"},
    ]
    dataset = classifier.IndexedStyleDataset(rows, lambda image: torch.zeros(1))

    assert dataset[0][1] == UNLEARNCANVAS_CLASSIFIER_STYLES.index("Seed_Images")
    assert dataset[1][1] == UNLEARNCANVAS_CLASSIFIER_STYLES.index("Mosaic")


def test_prepare_writes_the_sample_index_and_split_metadata(tmp_path: Path) -> None:
    anchors = {name: [f"A {name.lower()} {index}." for index in range(2)] for name in UNLEARNCANVAS_OBJECTS}
    prompt_root = tmp_path / "resources" / "anchor_prompts" / "finetune_prompts"
    prompt_root.mkdir(parents=True)
    for name, lines in anchors.items():
        (prompt_root / f"sd_prompt_{name}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    config = load_config(CONFIG)
    config["dataset"].update(prompts_per_object=2, train_prompts_per_object=1)
    samples = classifier.build_samples(config, tmp_path / "resources", "sana")
    dataset_root = tmp_path / "out" / "datasets" / "sana"
    for sample in samples:
        path = dataset_root / sample.relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x" * 2048)

    assert classifier.prepare_dataset(config, tmp_path / "resources", model="sana", output=tmp_path / "out") == 0

    assert len(read_csv(dataset_root / "samples.csv")) == 51 * 20 * 2
    assert len(read_csv(dataset_root / "images" / "validation" / "metadata.csv")) == 51 * 20
    assert "Train/validation: 18,360 / 2,040 images" in (dataset_root / "README.md").read_text(encoding="utf-8")


def test_generation_uses_each_sample_seed_and_skips_existing_images(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    anchors = {name: [f"A {name.lower()} {index}." for index in range(2)] for name in UNLEARNCANVAS_OBJECTS}
    prompt_root = tmp_path / "resources" / "anchor_prompts" / "finetune_prompts"
    prompt_root.mkdir(parents=True)
    for name, lines in anchors.items():
        (prompt_root / f"sd_prompt_{name}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    config = load_config(CONFIG)
    config["dataset"].update(prompts_per_object=2, train_prompts_per_object=1)
    seeds: list[int] = []

    class Adapter:
        device = torch.device("cpu")

        def generate_images(self, prompts: list[str], inference: object, **kwargs: object) -> object:
            generators = kwargs["generator"]
            assert isinstance(generators, list)
            seeds.extend(int(generator.initial_seed()) for generator in generators)
            noise = [np.random.default_rng(len(seeds) + index).integers(0, 255, (64, 64, 3)) for index in range(3)]
            images = [Image.fromarray(noise[index % 3].astype("uint8")) for index in range(len(prompts))]
            return type("Batch", (), {"value": images})()

    monkeypatch.setattr(classifier, "load_generator", lambda *_args, **_kwargs: (Adapter(), {}, 2))
    kwargs = {"model": "sana", "output": tmp_path / "out", "split": "validation", "limit": 3, "device": "cpu"}

    assert classifier.generate_dataset(config, tmp_path / "resources", **kwargs) == 0
    assert classifier.generate_dataset(config, tmp_path / "resources", **kwargs) == 0

    samples = classifier.build_samples(config, tmp_path / "resources", "sana")
    expected = [sample for sample in samples if sample.split == "validation"][:3]
    assert seeds == [sample.seed for sample in expected]
    assert all((tmp_path / "out" / "datasets" / "sana" / sample.relative_path).is_file() for sample in expected)
    assert '"generated": 3' in capsys.readouterr().out
