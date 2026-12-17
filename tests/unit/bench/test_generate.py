"""Benchmark generation on a toy adapter (``dscope.bench.generate``).

The toy adapter runs a two-block identity "transformer" on seeded per-row
noise for every inference step and paints each token of the last hidden state
into an 8 x 8 block of a 16 x 16 image, so steering hooks change the images and
unsteered rows reproduce their reference exactly.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from PIL import Image
from safetensors.torch import save_file
from torch import Tensor, nn

from dscope.bench import generate
from dscope.bench.cases import CaseSeed
from dscope.bench.generate import (
    capture_block_activation_steps,
    condition_token,
    dense_condition_name,
    direction_digest,
    generate_dense_conditions,
    generate_no_intervention,
    generate_references,
    generate_sae_conditions,
    generate_sae_worker,
    load_token_masks,
    masked_means,
    register_no_intervention_reference,
    register_prompt_rewrite,
    sae_condition_name,
)
from dscope.bench.runs import cond_dir, ref_dir
from dscope.hooks import HookSpec
from dscope.hub.digest import sha256_file
from dscope.index.index import FeatureIndex
from dscope.models import AdapterBatch
from dscope.models.environment import ModelEnvironment
from dscope.retrieval.match import retrieve_embedding
from dscope.retrieval.query import feature_query, feature_query_embeddings
from dscope.sae.base import SAEType

TOKENS = 4
HIDDEN = 8
UNIT = "toy_unit__layer_1__rms__topk"
RESIDUAL_RMS = [2.0, 3.0]
TEXT = {
    "red dress": torch.tensor([1.0, 0.2, 0.0]),
    "dress": torch.tensor([0.0, 1.0, 0.0]),
    "blue dress": torch.tensor([0.2, 0.0, 1.0]),
}
PROTOCOL: dict[str, Any] = {
    "experiment": {"layer": 1, "hook_mode": "block_output"},
    "retrieval": {
        "strategies": ["direct", "contrastive"],
        "encoder": {"model": "example/siglip", "revision": "b" * 40},
    },
}


class ToyAdapter:
    """Seeded noise through two identity blocks per step; images paint the last hidden state."""

    device = torch.device("cpu")

    def __init__(self) -> None:
        self.root = nn.Module()
        self.root.transformer_blocks = nn.ModuleList([nn.Identity(), nn.Identity()])
        self.calls: list[tuple[list[str], str]] = []

    def visual_transformer(self) -> nn.Module:
        return self.root

    def resolve_visual_hook(self, layer: int, hook_mode: str) -> HookSpec:
        assert hook_mode == "block_output"
        return HookSpec(
            name=f"block_{layer}",
            module_path=f"transformer_blocks.{layer}",
            activation_type="visual_resid_post",
            io="output",
        )

    def generate_images(
        self,
        prompts: Sequence[str],
        inference: dict[str, Any],
        *,
        generator: Sequence[torch.Generator],
        output_type: str,
    ) -> AdapterBatch:
        self.calls.append((list(prompts), output_type))
        base = torch.stack([torch.randn(TOKENS, HIDDEN, generator=rng) for rng in generator])
        offsets = torch.tensor([len(prompt) % 7 for prompt in prompts], dtype=torch.float32)[:, None, None]
        hidden = base
        for step in range(int(inference["num_inference_steps"])):
            hidden = (base + offsets) * (step + 1)
            for block in self.root.transformer_blocks:
                hidden = block(hidden)
        if output_type == "latent":
            return AdapterBatch(value=hidden)
        return AdapterBatch(value=[_paint(row) for row in hidden])


def _paint(hidden: Tensor) -> Image.Image:
    colors = np.clip(128.0 + 20.0 * hidden[:, :3].numpy(), 0, 255).astype(np.uint8)
    image = np.zeros((16, 16, 3), dtype=np.uint8)
    for token in range(TOKENS):
        row, col = divmod(token, 2)
        image[row * 8 : row * 8 + 8, col * 8 : col * 8 + 8] = colors[token]
    return Image.fromarray(image)


class FakeTextEncoder:
    """Returns the fixed ``TEXT`` vectors; records construction arguments and calls."""

    instances: list[dict[str, Any]] = []
    calls: list[str] = []

    def __init__(self, **kwargs: Any) -> None:
        self.instances.append(kwargs)

    def __call__(self, text: str) -> Tensor:
        self.calls.append(text)
        return TEXT[text]


def _environment(**overrides: Any) -> ModelEnvironment:
    values: dict[str, Any] = {
        "environment_id": "toy",
        "family": "sana",
        "adapter_name": "toy",
        "model_config": {"checkpoint": "toy/model", "revision": "r" * 40, "device": "cpu"},
        "inference": {"num_inference_steps": 2, "guidance_scale": 0.0},
        "fixed_batch_size": 3,
        "token_grid": (2, 2),
    }
    values.update(overrides)
    return ModelEnvironment(**values)


def _write_mask(path: Path, box: tuple[int, int, int, int] | None) -> None:
    mask = np.zeros((16, 16), dtype=np.uint8)
    if box is not None:
        left, top, right, bottom = box
        mask[top:bottom, left:right] = 255
    Image.fromarray(mask).save(path)


def _references(root: Path, cases: Sequence[Any], seeds: Sequence[int], boxes: dict[str, Any]) -> None:
    """Masks per case: ``boxes[case_id] = (source_box, target_box)`` in pixels of a 16 x 16 image."""
    for case in cases:
        for seed in seeds:
            directory = ref_dir(root, case.case_id, seed)
            directory.mkdir(parents=True, exist_ok=True)
            source_box, target_box = boxes[case.case_id]
            _write_mask(directory / "mask_source.png", source_box)
            if target_box is not None:
                _write_mask(directory / "mask_target.png", target_box)


def _feature_index(tmp_path: Path, checkpoint: Path) -> Path:
    embeddings = torch.nn.functional.normalize(
        torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, -1.0, 0.0], [0.0, 0.0, 1.0]]), dim=1
    )
    payload = tmp_path / "index.safetensors"
    save_file({"feature_ids": torch.tensor([3, 5, 9, 12]), "visual_embeddings": embeddings}, str(payload))
    manifest = tmp_path / "manifest.json"
    body = {
        "record_schema": "e303-feature-index.v1",
        "unit_id": UNIT,
        "checkpoint_sha256": sha256_file(checkpoint),
        "encoder": {"model": "example/siglip", "revision": "b" * 40},
        "payload": {"path": payload.name, "sha256": sha256_file(payload)},
        "evidence": {"top_unique_images": 64, "centroid": "toy centroid"},
    }
    manifest.write_text(json.dumps(body), encoding="utf-8")
    return manifest


@pytest.fixture
def toy(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    sae_checkpoint: Callable[[SAEType, str], Path],
    kit: SimpleNamespace,
) -> SimpleNamespace:
    """Toy adapter, SAE unit and feature index, two cases (one with a one-token mask) and their references."""
    adapter = ToyAdapter()
    monkeypatch.setattr(generate, "load_adapter", lambda _environment: adapter)
    monkeypatch.setattr(generate, "SiglipTextEncoder", FakeTextEncoder)
    monkeypatch.setattr(generate, "_HIDDEN_WIDTH", HIDDEN)
    FakeTextEncoder.instances.clear()
    FakeTextEncoder.calls.clear()
    checkpoint = sae_checkpoint("topk", UNIT)
    index = _feature_index(tmp_path, checkpoint)
    cases = [
        kit.case("color-001-ctx01"),
        kit.case("color-001-ctx06", difficulty="explicit-conflict"),
    ]
    references = tmp_path / "refs"
    boxes = {"color-001-ctx01": ((0, 0, 16, 8), (0, 8, 16, 16)), "color-001-ctx06": ((0, 0, 8, 8), (0, 0, 16, 8))}
    _references(references, cases, [0], boxes)
    asset = {
        "unit_id": UNIT,
        "checkpoint_path": checkpoint,
        "checkpoint_sha256": sha256_file(checkpoint),
        "feature_index_path": index,
        "feature_index_sha256": sha256_file(index),
    }
    return SimpleNamespace(adapter=adapter, cases=cases, references=references, asset=asset, index=index)


def _rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_condition_names_and_tokens() -> None:
    assert [condition_token(value) for value in (0.05, 0.1, 1.0, 1.5, -0.5, 2.0)] == [
        "0p05",
        "0p1",
        "1",
        "1p5",
        "neg0p5",
        "2",
    ]
    assert sae_condition_name("u", 0.3, strategy_token="__contrastive") == "sae__u__contrastive__rho0p3"
    assert sae_condition_name("u", 0.3, strategy_token="") == "sae__u__rho0p3"
    assert dense_condition_name(0.75) == "steering_vector__rho0p75"


def test_reference_runner_materializes_paired_source_and_target(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, kit: SimpleNamespace
) -> None:
    adapter = ToyAdapter()
    monkeypatch.setattr(generate, "load_adapter", lambda _environment: adapter)
    cases = [kit.case("color-001-ctx01"), kit.case("color-001-ctx02")]

    result = generate_references({}, _environment(), cases, output_root=tmp_path, seeds=[0])

    assert result == {"generated": 4, "skipped": 0}
    directory = tmp_path / "references" / "color-001-ctx01" / "seed0"
    assert (directory / "source.png").is_file()
    assert (directory / "target.png").is_file()
    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["conditions"] == {"prompt_rewrite": {}}
    # Source and target share the per-row noise: one fixed batch per prompt set, padded to 3 rows.
    assert adapter.calls == [
        ([cases[0].source_prompt, cases[1].source_prompt, cases[1].source_prompt], "pil"),
        ([cases[0].target_prompt, cases[1].target_prompt, cases[1].target_prompt], "pil"),
    ]
    assert generate_references({}, _environment(), cases, output_root=tmp_path, seeds=[0]) == {
        "generated": 0,
        "skipped": 4,
    }


def test_no_intervention_regenerates_or_reuses_the_source(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, kit: SimpleNamespace
) -> None:
    monkeypatch.setattr(generate, "load_adapter", lambda _environment: ToyAdapter())
    case = kit.case()
    result = generate_no_intervention(
        _environment(), [case], output_root=tmp_path / "run", references_root=tmp_path / "refs", seeds=[0]
    )
    assert result == {"generated": 1, "skipped": 0}
    assert (cond_dir(tmp_path / "run", "no_intervention", case.case_id, 0) / "steered.png").is_file()

    register_no_intervention_reference(_environment(), output_root=tmp_path / "reuse", references_root="refs")
    register_prompt_rewrite(_environment(), output_root=tmp_path / "reuse", references_root="refs")
    manifest = json.loads((tmp_path / "reuse" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["conditions"] == {"no_intervention": {"reuse_source_reference": True}, "prompt_rewrite": {}}
    assert manifest["references_root"] == "refs"


def test_block_capture_keeps_every_inference_step(kit: SimpleNamespace) -> None:
    adapter = ToyAdapter()
    environment = _environment(fixed_batch_size=1)
    spec = adapter.resolve_visual_hook(1, "block_output")

    values = capture_block_activation_steps(adapter, environment, spec, [CaseSeed(kit.case(), 42)], target=False)  # type: ignore[arg-type]

    assert len(values) == 2
    assert torch.equal(values[1], 2 * values[0])
    assert adapter.calls[-1][1] == "latent"
    with pytest.raises(ValueError, match="output hook"):
        capture_block_activation_steps(
            adapter,  # type: ignore[arg-type]
            environment,
            HookSpec(name="x", module_path="transformer_blocks.1", activation_type="visual_resid_post", io="input"),
            [CaseSeed(kit.case(), 42)],
            target=False,
        )


def test_token_masks_and_masked_means(tmp_path: Path, kit: SimpleNamespace) -> None:
    cases = [kit.case("color-001-ctx01"), kit.case("color-001-ctx02")]
    _references(
        tmp_path, cases, [0], {"color-001-ctx01": ((0, 0, 16, 8), None), "color-001-ctx02": ((0, 0, 8, 8), None)}
    )
    batch = [CaseSeed(cases[0], 0), CaseSeed(cases[1], 0)]
    masks, active = load_token_masks(tmp_path, batch, _environment(), target=False)
    assert masks.tolist() == [[True, True, False, False], [True, False, False, False]]
    assert active.tolist() == [True, False]
    target_masks, target_active = load_token_masks(tmp_path, batch, _environment(), target=True)
    assert not target_masks.any() and target_active.tolist() == [False, False]
    value = torch.arange(2 * TOKENS * 3, dtype=torch.float32).reshape(2, TOKENS, 3)
    means, mean_active = masked_means(value, masks)
    assert torch.equal(means[0], value[0, :2].mean(dim=0))
    assert torch.equal(means[1], torch.zeros(3)) and mean_active.tolist() == [True, False]
    assert direction_digest(means[0]) == hashlib.sha256(means[0].numpy().tobytes()).hexdigest()


def test_sae_conditions_retrieve_steer_with_relative_l2_and_resume(toy: SimpleNamespace, tmp_path: Path) -> None:
    run = tmp_path / "run"
    kwargs: dict[str, Any] = {
        "output_root": run,
        "references_root": toy.references,
        "seeds": [0],
        "assets": [toy.asset],
        "strengths": [0.1, 0.5],
        "cache_dir": None,
        "local_files_only": True,
        "residual_rms_by_step": RESIDUAL_RMS,
        "retrieval_strategy": "contrastive",
    }

    result = generate_sae_worker(PROTOCOL, _environment(), toy.cases, **kwargs)

    assert result == {"generated": 4, "skipped": 0}
    assert FakeTextEncoder.instances[0]["model_id"] == "example/siglip"
    assert FakeTextEncoder.calls == ["blue dress", "dress", "red dress"]
    conditions = [sae_condition_name(UNIT, rho, strategy_token="__contrastive") for rho in (0.1, 0.5)]
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    assert set(manifest["conditions"]) == set(conditions)
    assert manifest["references_root"] == str(toy.references)

    index = FeatureIndex.load(toy.index)
    embeddings = feature_query_embeddings(toy.cases, "contrastive", lambda text: TEXT[text])
    expected = {
        case.case_id: retrieve_embedding(
            index, feature_query(case, "contrastive"), embeddings[feature_query(case, "contrastive")]
        )
        for case in toy.cases
    }
    for condition, rho in zip(conditions, (0.1, 0.5), strict=True):
        rows = {row["case_id"]: row for row in _rows(run / "conditions" / condition / "generation.jsonl")}
        assert set(rows) == {case.case_id for case in toy.cases}
        active, inactive = rows["color-001-ctx01"], rows["color-001-ctx06"]
        for case_id, row in rows.items():
            assert row["feature_id"] == expected[case_id].feature_id
            assert row["retrieval_score"] == pytest.approx(expected[case_id].score)
            assert row["retrieval_strategy"] == "contrastive"
            assert row["retrieval_evidence_count"] == 64
            assert row["retrieval_embedding_variant"] == "toy centroid"
            assert row["feature_index_sha256"] == index.manifest_sha256
            assert row["rho"] == rho
            assert (cond_dir(run, condition, case_id, 0) / "steered.png").is_file()
        assert active["retrieval_query"] == "red dress - dress"
        assert inactive["retrieval_query"] == "red dress - blue dress"
        assert inactive["retrieval_base"] == "blue dress"
        assert active["active_mask"] is True and inactive["active_mask"] is False
        assert active["applied_rho"] == pytest.approx(rho)
        assert active["target_delta_l2_by_step"] == pytest.approx([rho * value for value in RESIDUAL_RMS])
        assert active["actual_delta_l2_by_step"] == pytest.approx(active["target_delta_l2_by_step"], rel=1e-5)
        assert inactive["applied_rho"] == 0.0 and inactive["actual_delta_l2_by_step"] == [0.0, 0.0]

    # An inactive row is not steered: its image is the unsteered generation of the same prompt and seed.
    unsteered = toy.adapter.generate_images(
        [toy.cases[1].source_prompt],
        _environment().inference,
        generator=[torch.Generator().manual_seed(0)],
        output_type="pil",
    ).value[0]
    steered = Image.open(cond_dir(run, conditions[0], "color-001-ctx06", 0) / "steered.png")
    assert np.array_equal(np.asarray(steered), np.asarray(unsteered))
    active_image = Image.open(cond_dir(run, conditions[1], "color-001-ctx01", 0) / "steered.png")
    reference = toy.adapter.generate_images(
        [toy.cases[0].source_prompt],
        _environment().inference,
        generator=[torch.Generator().manual_seed(0)],
        output_type="pil",
    ).value[0]
    assert not np.array_equal(np.asarray(active_image), np.asarray(reference))

    assert generate_sae_worker(PROTOCOL, _environment(), toy.cases, **kwargs) == {"generated": 0, "skipped": 4}


def test_sae_conditions_stream_batches_without_images(toy: SimpleNamespace, tmp_path: Path) -> None:
    run = tmp_path / "run"
    batches: list[tuple[str, list[str]]] = []
    finished: list[str] = []
    one_strategy = {**PROTOCOL, "retrieval": {**PROTOCOL["retrieval"], "strategies": ["direct"]}}

    result = generate_sae_conditions(
        one_strategy,
        _environment(),
        toy.cases,
        output_root=run,
        references_root=toy.references,
        seeds=[0],
        unit_id=UNIT,
        checkpoint_path=toy.asset["checkpoint_path"],
        checkpoint_sha256=toy.asset["checkpoint_sha256"],
        feature_index_path=toy.index,
        feature_index_sha256=toy.asset["feature_index_sha256"],
        strengths=[0.2],
        cache_dir=None,
        local_files_only=True,
        residual_rms_by_step=RESIDUAL_RMS,
        batch_callback=lambda condition, rows, images: batches.append((condition, [row["case_id"] for row in rows])),
        condition_callback=finished.append,
        skip_condition=lambda condition: False,
        write_images=False,
    )

    assert result == {"generated": 2, "skipped": 0}
    assert batches == [(f"sae__{UNIT}__rho0p2", ["color-001-ctx01", "color-001-ctx06"])]
    assert finished == [f"sae__{UNIT}__rho0p2"]
    assert not list(run.rglob("steered.png"))
    assert len(_rows(run / "conditions" / f"sae__{UNIT}__rho0p2" / "generation.jsonl")) == 2


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"residual_rms_by_step": [1.0]}, "relative-L2 schedule has 1 values"),
        ({"retrieval_strategy": "fused"}, "not registered"),
        ({"checkpoint_sha256": "0" * 64}, "checkpoint SHA256 mismatch"),
        ({"write_images": False}, "requires a batch callback"),
    ],
)
def test_sae_conditions_reject_invalid_inputs(
    toy: SimpleNamespace, tmp_path: Path, change: dict[str, Any], message: str
) -> None:
    kwargs: dict[str, Any] = {
        "output_root": tmp_path / "run",
        "references_root": toy.references,
        "seeds": [0],
        "unit_id": UNIT,
        "checkpoint_path": toy.asset["checkpoint_path"],
        "checkpoint_sha256": toy.asset["checkpoint_sha256"],
        "feature_index_path": toy.index,
        "feature_index_sha256": toy.asset["feature_index_sha256"],
        "strengths": [0.2],
        "cache_dir": None,
        "local_files_only": True,
        "residual_rms_by_step": RESIDUAL_RMS,
        "query_embeddings": {"red dress": TEXT["red dress"]},
    }
    kwargs.update(change)
    with pytest.raises(ValueError, match=message):
        generate_sae_conditions(PROTOCOL, _environment(), toy.cases[:1], **kwargs)


def test_sae_worker_reuses_query_embeddings_and_adapter(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, kit: SimpleNamespace
) -> None:
    adapter = object()
    generated: list[dict[str, Any]] = []

    def fake_generate(*_args: Any, **kwargs: Any) -> dict[str, int]:
        generated.append(kwargs)
        return {"generated": 2, "skipped": 1}

    FakeTextEncoder.calls.clear()
    monkeypatch.setattr(generate, "SiglipTextEncoder", FakeTextEncoder)
    monkeypatch.setattr(generate, "load_adapter", lambda _environment: adapter)
    monkeypatch.setattr(generate, "generate_sae_conditions", fake_generate)
    callback, batch_callback, skip = object(), object(), object()
    assets = [
        {
            "unit_id": unit_id,
            "checkpoint_path": f"{unit_id}.pt",
            "checkpoint_sha256": "checkpoint",
            "feature_index_path": f"{unit_id}.json",
            "feature_index_sha256": "index",
        }
        for unit_id in ("a", "b")
    ]

    result = generate_sae_worker(
        PROTOCOL,
        _environment(),
        [kit.case()],
        output_root=tmp_path,
        references_root=tmp_path,
        seeds=[42],
        assets=assets,
        strengths=[0.1],
        strengths_by_unit={"a": [0.1], "b": [0.2, 0.3]},
        cache_dir=None,
        local_files_only=True,
        residual_rms_by_step=RESIDUAL_RMS,
        batch_callback=batch_callback,  # type: ignore[arg-type]
        condition_callback=callback,  # type: ignore[arg-type]
        skip_condition=skip,  # type: ignore[arg-type]
        write_images=False,
    )

    assert result == {"generated": 4, "skipped": 2}
    assert FakeTextEncoder.calls == ["red dress"]
    assert [item["unit_id"] for item in generated] == ["a", "b"]
    assert [item["strengths"] for item in generated] == [[0.1], [0.2, 0.3]]
    assert all(item["adapter"] is adapter for item in generated)
    assert generated[0]["query_embeddings"] is generated[1]["query_embeddings"]
    assert all(item["batch_callback"] is batch_callback for item in generated)
    assert all(item["condition_callback"] is callback and item["skip_condition"] is skip for item in generated)
    assert all(item["write_images"] is False and item["residual_rms_by_step"] == RESIDUAL_RMS for item in generated)
    with pytest.raises(ValueError, match="at least one unit"):
        generate_sae_worker(
            PROTOCOL,
            _environment(),
            [kit.case()],
            output_root=tmp_path,
            references_root=tmp_path,
            seeds=[42],
            assets=[],
            strengths=[0.1],
            cache_dir=None,
            local_files_only=True,
            residual_rms_by_step=RESIDUAL_RMS,
        )


def test_dense_conditions_use_per_step_masked_mean_differences(toy: SimpleNamespace, tmp_path: Path) -> None:
    run = tmp_path / "run"
    streamed: list[tuple[str, int, int]] = []
    finished: list[str] = []

    result = generate_dense_conditions(
        PROTOCOL,
        _environment(),
        toy.cases,
        output_root=run,
        references_root=toy.references,
        seeds=[0],
        strengths=[0.1, 0.2],
        residual_rms_by_step=RESIDUAL_RMS,
        batch_callback=lambda condition, rows, images: streamed.append((condition, len(rows), len(images))),
        condition_callback=finished.append,
    )

    assert result == {"generated": 4, "skipped": 0}
    assert streamed == [("steering_vector__rho0p1", 2, 2), ("steering_vector__rho0p2", 2, 2)]
    assert finished == ["steering_vector__rho0p1", "steering_vector__rho0p2"]
    rows = {row["case_id"]: row for row in _rows(run / "conditions" / "steering_vector__rho0p1" / "generation.jsonl")}
    active, inactive = rows["color-001-ctx01"], rows["color-001-ctx06"]
    assert active["active_mask"] is True and inactive["active_mask"] is False
    assert active["target_delta_l2_by_step"] == pytest.approx([0.1 * value for value in RESIDUAL_RMS])

    environment = _environment()
    batch = [CaseSeed(toy.cases[0], 0), CaseSeed(toy.cases[1], 0), CaseSeed(toy.cases[1], 0, padding=True)]
    spec = toy.adapter.resolve_visual_hook(1, "block_output")
    source_masks, _ = load_token_masks(run, batch, environment, target=False)
    target_masks, _ = load_token_masks(run, batch, environment, target=True)
    source_steps = capture_block_activation_steps(toy.adapter, environment, spec, batch, target=False)
    target_steps = capture_block_activation_steps(toy.adapter, environment, spec, batch, target=True)
    digests = [
        direction_digest((masked_means(target, target_masks)[0] - masked_means(source, source_masks)[0])[0])
        for source, target in zip(source_steps, target_steps, strict=True)
    ]
    assert active["direction_sha256_by_step"] == digests
    assert (cond_dir(run, "steering_vector__rho0p2", "color-001-ctx06", 0) / "steered.png").is_file()
    assert generate_dense_conditions(
        PROTOCOL,
        _environment(),
        toy.cases,
        output_root=run,
        references_root=toy.references,
        seeds=[0],
        strengths=[0.1],
        residual_rms_by_step=RESIDUAL_RMS,
        skip_condition=lambda condition: condition == "steering_vector__rho0p1",
    ) == {"generated": 0, "skipped": 0}
    with pytest.raises(ValueError, match="relative-L2 schedule"):
        generate_dense_conditions(
            PROTOCOL,
            _environment(),
            toy.cases,
            output_root=run,
            references_root=toy.references,
            seeds=[0],
            strengths=[0.1],
            residual_rms_by_step=[],
        )
