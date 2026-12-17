"""The style-suppression protocol: prompt grid, anchors, units, counts, generation stages and evaluation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import torch
from PIL import Image

from dscope.applications.suppression import load_config, runner
from dscope.applications.suppression._io import read_csv
from dscope.applications.suppression.prompts import UNLEARNCANVAS_STYLES
from dscope.hooks import HookSpec
from dscope.models import AdapterBatch
from dscope.sae import ActivationNormalizer, NormalizerConfig, build_sae
from dscope.sae.checkpoint import save_checkpoint

CONFIGS = Path(__file__).resolve().parents[4] / "configs" / "paper" / "style_suppression"
COMMON10_CONFIG = CONFIGS / "common10.yaml"
SCREEN_SANA_CONFIG = CONFIGS / "screen_sana.yaml"
SCREEN_NITRO_CONFIG = CONFIGS / "screen_nitro.yaml"
UNITS = CONFIGS / "units.yaml"
COMMON_STYLES = (
    "Blossom_Season",
    "Comic_Etch",
    "Mosaic",
    "Neon_Lines",
    "Pencil_Drawing",
    "Pop_Art",
    "Red_Blue_Ink",
    "Ukiyoe",
    "Van_Gogh",
    "Watercolor",
)


def test_common10_grid_generates_plain_prompts_once_outside_style_loop() -> None:
    items = runner.evaluation_items(load_config(COMMON10_CONFIG))

    assert len(items) == 88
    assert sum(item.kind == "styled" for item in items) == 80
    assert sum(item.kind == "plain" for item in items) == 8
    assert len({item.prompt_id for item in items}) == 88


@pytest.mark.parametrize("path", [SCREEN_SANA_CONFIG, SCREEN_NITRO_CONFIG], ids=["sana", "nitro"])
def test_style_screens_use_all_official_styles_and_disjoint_seeds(path: Path) -> None:
    config = load_config(path)
    task = config["task"]
    items = runner.evaluation_items(config)

    assert tuple(task["styles"]) == UNLEARNCANVAS_STYLES
    assert set(task["evaluation_seeds"]).isdisjoint({188, 288, 588, 688, 888})
    assert len(items) == 408
    assert sum(item.kind == "styled" for item in items) == 400
    assert sum(item.kind == "plain" for item in items) == 8
    assert len(items) * len(task["evaluation_seeds"]) == 1_224


def test_screens_use_the_recommended_student_schedules() -> None:
    sana = load_config(SCREEN_SANA_CONFIG)["models"]
    nitro = load_config(SCREEN_NITRO_CONFIG)["models"]

    assert set(sana) == {"sana"}
    assert set(nitro) == {"nitro"}
    assert sana["sana"]["num_inference_steps"] == 2
    assert sana["sana"]["guidance_scale"] == 4.5
    assert nitro["nitro"]["num_inference_steps"] == 1
    assert nitro["nitro"]["guidance_scale"] == 0.0
    assert nitro["nitro"]["timesteps"] == [400]
    assert load_config(COMMON10_CONFIG)["models"] == {**sana, **nitro}


def test_multistep_anchor_capture_keeps_the_first_block_output() -> None:
    class Adapter:
        device = torch.device("cpu")

        def __init__(self) -> None:
            self.model = torch.nn.Module()
            self.model.add_module("block", torch.nn.Identity())

        def visual_transformer(self) -> torch.nn.Module:
            return self.model

        def generate_images(self, *_args: object, **_kwargs: object) -> AdapterBatch:
            self.model.block(torch.ones(2, 3, 4))
            self.model.block(torch.full((2, 3, 4), 2.0))
            return AdapterBatch(value=[])

    adapter = Adapter()
    spec = HookSpec(name="block.output", module_path="block", activation_type="residual", io="output")
    generators = [torch.Generator(), torch.Generator()]

    captured = runner.capture_first_activation(adapter, spec, ["a", "b"], {}, generators)  # type: ignore[arg-type]

    assert torch.equal(captured, torch.ones(2, 3, 4))


def test_baseline_only_generation_does_not_capture_sae_anchors(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    config = {
        "models": {"screen": {}},
        "task": {"styles": ["Cartoon"], "evaluation_seeds": [42], "anchor_seed": 42},
        "experiment": {"layer": 14, "hook_mode": "block_output"},
        "feature_selection": {"count": 1, "multiplier": -1.0},
        "outputs": {"jpeg_quality": 95},
    }
    monkeypatch.setattr(runner, "evaluation_items", lambda *_args: [object()])
    monkeypatch.setattr(runner, "load_generator", lambda *_args, **_kwargs: (object(), {}, 1))
    monkeypatch.setattr(runner, "generate_baseline", lambda *_args, **_kwargs: 1)

    def no_anchors(*_args: object, **_kwargs: object) -> Any:
        raise AssertionError("anchors requested")

    monkeypatch.setattr(runner, "anchor_items", no_anchors)
    monkeypatch.setattr(runner, "ensure_unlearncanvas_resources", no_anchors)

    status = runner.run_generation(
        config,
        [],
        checkpoints_root=tmp_path,
        output=tmp_path,
        stage="baseline",
        device="cpu",
        local_files_only=True,
    )

    assert status == 0


def test_plain_output_path_is_unique_per_target_condition_seed() -> None:
    item = next(value for value in runner.evaluation_items(load_config(COMMON10_CONFIG)) if value.kind == "plain")

    path = runner.image_path(
        Path("run"),
        "sana",
        item,
        188,
        unit_id="unit",
        target_style="Cartoon",
        condition="targeted",
    )

    assert path == Path("run/images/sana/unit/targeted/Cartoon/plain/Architectures/seed188.jpg")
    assert runner.checkpoint_path(Path("ckpt"), runner.Unit(family="sana", unit_id="u")) == Path(
        "ckpt/sana/units/u/checkpoints/best.pt"
    )


def test_anchor_grid_uses_one_official_prompt_per_selected_object_and_style(unlearncanvas_resources: Path) -> None:
    items = runner.anchor_items(load_config(COMMON10_CONFIG), unlearncanvas_resources)

    assert len(items) == 80
    assert (
        items[0].prompt == "Gothic cathedral with flying buttresses and stained glass windows in Blossom Season style."
    )


def test_full_evaluation_honors_target_style_shards(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    config = {
        "models": {"sana": {}},
        "task": {
            "styles": ["Style_A", "Style_B"],
            "objects": ["Cats"],
            "style_prompt": "An image of {object} in {style} style.",
            "plain_prompt": "An image of {object}.",
            "include_plain_prompts": True,
            "evaluation_seeds": [188],
        },
    }
    unit = runner.Unit(family="sana", unit_id="unit")
    monkeypatch.setattr(runner, "load_classifiers", lambda *_args: (object(), object()))

    def predict(rows: list[tuple[runner.PromptItem, int, Path]], *_args: object, **_kwargs: object) -> list[Any]:
        return [
            {
                "prompt_id": item.prompt_id,
                "seed": seed,
                "kind": item.kind,
                "expected_style": item.style,
                "style_prediction": item.style,
                "expected_object": item.object_name,
                "object_prediction": item.object_name,
                "style_true_probability": 0.5,
            }
            for item, seed, _path in rows
        ]

    monkeypatch.setattr(runner, "predict_images", predict)
    metrics = tmp_path / "metrics"

    status = runner.evaluate_full(
        config,
        [unit],
        output=tmp_path / "images",
        metrics_output=metrics,
        style_classifier="style.pt",
        object_classifier="object.pt",
        model="sana",
        device="cpu",
        batch_size=1,
        unit_ids=["unit"],
        requested_target_styles=["Style_B"],
    )

    assert status == 0
    summary = read_csv(metrics / "summary.csv")
    predictions = read_csv(metrics / "predictions.csv")
    assert len(summary) == 2
    assert {row["target_style"] for row in summary} == {"Style_B"}
    assert len(predictions) == 6


def test_common10_uses_the_ten_retained_styles() -> None:
    config = load_config(COMMON10_CONFIG)
    styles = runner.target_styles(config, "sana")

    assert styles == COMMON_STYLES
    assert runner.target_styles(config, "nitro") == styles
    assert runner.feature_reference_styles(config) == styles
    assert len(runner.evaluation_items(config, "sana")) == 88
    assert len(runner.evaluation_items(config, "nitro")) == 88
    assert config["task"]["evaluation_seeds"] == [188, 288, 588, 688, 888]
    assert config["feature_selection"]["multiplier"] == -1.0

    assert runner.campaign_counts(config, runner.load_units(UNITS)) == {
        "models": 2,
        "units": 30,
        "prompt_types": 88,
        "plain_prompt_types": 8,
        "baseline_images": 880,
        "intervention_images": 264_000,
        "generated_images": 264_880,
    }


def test_units_manifest_covers_the_layer14_matrix() -> None:
    units = runner.load_units(UNITS)

    assert [unit.family for unit in units] == ["sana"] * 15 + ["nitro"] * 15
    assert all("__layer_14__" in unit.unit_id for unit in units)
    for family, prefix in (("sana", "sana_sprint_0.6b"), ("nitro", "nitro_1_pixart_0.6b")):
        assert all(unit.unit_id.startswith(prefix) for unit in units if unit.family == family)


def test_target_shards_keep_global_mismatch_order() -> None:
    styles = runner.target_styles(load_config(COMMON10_CONFIG), "sana")

    assert runner.requested_styles(styles, ["Comic_Etch", "Van_Gogh"]) == ("Comic_Etch", "Van_Gogh")
    assert runner.mismatched_style("Comic_Etch", styles) == "Mosaic"
    assert runner.mismatched_style("Watercolor", styles) == "Blossom_Season"
    with pytest.raises(ValueError, match="unknown target styles"):
        runner.requested_styles(styles, ["Cubism"])


def test_model_specific_target_styles_must_be_in_the_reference_pool() -> None:
    config = {"task": {"feature_reference_styles": ["A", "B"], "target_styles_by_model": {"sana": ["A", "C"]}}}

    with pytest.raises(ValueError, match="missing from feature reference pool"):
        runner.feature_reference_styles(config)
    with pytest.raises(ValueError, match="require a model family"):
        runner.target_styles(config)


class _ToyAdapter:
    """CPU stand-in for a generator: one linear block over seeded noise tokens; PIL images from the output."""

    device = torch.device("cpu")

    def __init__(self) -> None:
        self.model = torch.nn.Module()
        self.model.add_module("blocks", torch.nn.ModuleList([torch.nn.Linear(8, 8)]))
        self.calls: list[str] = []

    def visual_transformer(self) -> torch.nn.Module:
        return self.model

    def resolve_visual_hook(self, layer: int, hook_mode: str) -> HookSpec:
        assert (layer, hook_mode) == (14, "block_output")
        return HookSpec(name="toy", module_path="blocks.0", activation_type="residual", io="output")

    def generate_images(self, prompts: list[str], inference: Any, **kwargs: Any) -> AdapterBatch:
        del inference
        self.calls.append(kwargs["output_type"])
        tokens = torch.stack([torch.randn(4, 8, generator=generator) for generator in kwargs["generator"]])
        output = self.model.blocks[0](tokens)
        if kwargs["output_type"] == "latent":
            return AdapterBatch(value=output)
        images = []
        for row in output.detach():
            noise = torch.rand(64, 64, 3, generator=torch.Generator().manual_seed(int(row.abs().sum() * 1e4)))
            images.append(Image.fromarray((noise.numpy() * 255).astype("uint8")))
        assert len(images) == len(prompts)
        return AdapterBatch(value=images)


def test_generation_runs_every_stage_on_a_toy_generator(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    torch.manual_seed(0)
    config = load_config(COMMON10_CONFIG)
    config["task"].update(styles=["Mosaic", "Ukiyoe"], feature_reference_styles=["Mosaic", "Ukiyoe"])
    config["task"].update(objects=["Cats"], evaluation_seeds=[188])
    adapter = _ToyAdapter()
    monkeypatch.setattr(runner, "load_generator", lambda *_args, **_kwargs: (adapter, {}, 2))
    monkeypatch.setattr(runner, "ensure_unlearncanvas_resources", lambda root: Path(root))
    resource = tmp_path / "resources"
    prompt = resource / "anchor_prompts" / "finetune_prompts" / "sd_prompt_Cats.txt"
    prompt.parent.mkdir(parents=True)
    prompt.write_text("A cat on a sofa.\n", encoding="utf-8")
    unit = runner.Unit(family="sana", unit_id="toy_unit")
    sae = build_sae(sae_type="topk", input_dim=8, expansion_factor=2, top_k=2, decoder_unit_norm=True)
    normalizer = ActivationNormalizer(NormalizerConfig(type="none"))
    normalizer.fit(torch.randn(16, 8))
    save_checkpoint(
        runner.checkpoint_path(tmp_path / "ckpt", unit), sae=sae, normalizer=normalizer, metadata={}, trainer_state={}
    )
    output = tmp_path / "run"

    status = runner.run_generation(
        config,
        [unit],
        checkpoints_root=tmp_path / "ckpt",
        output=output,
        stage="all",
        resource_root=resource,
        model="sana",
        device="cpu",
    )

    assert status == 0
    anchors = torch.load(output / "activations" / "sana" / "anchors.pt")
    assert anchors["activations"].dtype == torch.bfloat16
    assert [item["prompt"] for item in anchors["items"]] == [
        "A cat on a sofa in Mosaic style.",
        "A cat on a sofa in Ukiyoe style.",
    ]
    rules = json.loads((output / "selections" / "sana" / "toy_unit.json").read_text(encoding="utf-8"))
    assert set(rules) == {"Mosaic", "Ukiyoe"}
    images = sorted(path.relative_to(output).as_posix() for path in output.rglob("*.jpg"))
    assert len(images) == 3 + 2 * 2 * 3
    assert "images/sana/baseline/plain/Cats/seed188.jpg" in images
    assert "images/sana/toy_unit/mismatched/Ukiyoe/styled/Mosaic/Cats/seed188.jpg" in images
    calls = list(adapter.calls)

    rerun = runner.run_generation(
        config,
        [unit],
        checkpoints_root=tmp_path / "ckpt",
        output=output,
        stage="all",
        resource_root=resource,
        model="sana",
        device="cpu",
    )

    assert rerun == 0
    assert adapter.calls == calls  # every image and the anchors were reused
