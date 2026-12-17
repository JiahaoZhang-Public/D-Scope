"""``dscope steer --rho`` applies the intervention of ``dscope bench generate`` to a benchmark case.

A toy generator (seeded noise through two identity blocks per step, hooks on
block 1, the last hidden state painted into a 16 x 16 image) records the
hooked block's output at every step. The benchmark's SAE condition and the
paper mode of ``dscope steer`` (same environment, calibration record, unit,
feature, rho, seed and the case's source mask) must pass identical inputs to
the shared batch function, produce identical block outputs at every step, the
same relative-L2 records and the same image.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
import yaml
from PIL import Image
from safetensors.torch import save_file
from torch import Tensor, nn

from dscope.bench import generate
from dscope.bench.runs import cond_dir, ref_dir
from dscope.cli import main
from dscope.hooks import HookSpec
from dscope.hub.digest import sha256_file
from dscope.models import AdapterBatch
from dscope.models.environment import resolve_environment
from dscope.sae.base import SAEType
from dscope.steering import generation
from dscope.steering import run as steering_run

TOKENS = 4
HIDDEN = 8
UNIT = "toy_unit__layer_1__rms__topk"
RESIDUAL_RMS = [2.0, 3.0]
TEXT = {
    "red dress": torch.tensor([1.0, 0.2, 0.0]),
    "blue dress": torch.tensor([0.2, 0.0, 1.0]),
    "dress": torch.tensor([0.0, 1.0, 0.0]),
}
PROTOCOL: dict[str, Any] = {
    "experiment": {"layer": 1, "hook_mode": "block_output"},
    "retrieval": {"strategies": ["direct"], "encoder": {"model": "example/siglip", "revision": "b" * 40}},
    "model_environments": [
        {
            "id": "toy",
            "family": "sana",
            "adapter": "toy",
            "checkpoint": "toy/model",
            "revision": "r" * 40,
            "inference_steps": 2,
            "guidance_scale": 0.0,
            "fixed_batch_size": 3,
            "token_grid": [2, 2],
        }
    ],
}


class TracingToyAdapter:
    """Seeded per-row noise through two identity blocks per step; records block 1's (hooked) output per step."""

    device = torch.device("cpu")

    def __init__(self) -> None:
        self.root = nn.Module()
        self.root.transformer_blocks = nn.ModuleList([nn.Identity(), nn.Identity()])
        self.calls: list[list[str]] = []
        self.traces: list[list[Tensor]] = []  # per generation call: block-1 outputs, one per step

    def load(self, _config: Any) -> None:
        return None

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
        self.calls.append(list(prompts))
        trace: list[Tensor] = []
        base = torch.stack([torch.randn(TOKENS, HIDDEN, generator=rng) for rng in generator])
        offsets = torch.tensor([len(prompt) % 7 for prompt in prompts], dtype=torch.float32)[:, None, None]
        hidden = base
        for step in range(int(inference["num_inference_steps"])):
            hidden = (base + offsets) * (step + 1)
            for block in self.root.transformer_blocks:
                hidden = block(hidden)
            trace.append(hidden.clone())
        self.traces.append(trace)
        assert output_type == "pil"
        return AdapterBatch(value=[_paint(row) for row in hidden])


def _paint(hidden: Tensor) -> Image.Image:
    colors = np.clip(128.0 + 20.0 * hidden[:, :3].numpy(), 0, 255).astype(np.uint8)
    image = np.zeros((16, 16, 3), dtype=np.uint8)
    for token in range(TOKENS):
        row, col = divmod(token, 2)
        image[row * 8 : row * 8 + 8, col * 8 : col * 8 + 8] = colors[token]
    return Image.fromarray(image)


class FakeTextEncoder:
    def __init__(self, **_kwargs: Any) -> None:
        return None

    def __call__(self, text: str) -> Tensor:
        return TEXT[text]


def _feature_index(root: Path, checkpoint: Path) -> Path:
    embeddings = torch.nn.functional.normalize(
        torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, -1.0, 0.0], [0.0, 0.0, 1.0]]), dim=1
    )
    payload = root / "index.safetensors"
    save_file({"feature_ids": torch.tensor([3, 5, 9, 12]), "visual_embeddings": embeddings}, str(payload))
    manifest = root / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "record_schema": "e303-feature-index.v1",
                "unit_id": UNIT,
                "checkpoint_sha256": sha256_file(checkpoint),
                "encoder": {"model": "example/siglip", "revision": "b" * 40},
                "payload": {"path": payload.name, "sha256": sha256_file(payload)},
                "evidence": {"top_unique_images": 64, "centroid": "toy centroid"},
            }
        ),
        encoding="utf-8",
    )
    return manifest


def _write_mask(path: Path, box: tuple[int, int, int, int]) -> None:
    mask = np.zeros((16, 16), dtype=np.uint8)
    left, top, right, bottom = box
    mask[top:bottom, left:right] = 255
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask).save(path)


def _calibration_record(path: Path) -> Path:
    path.write_text(
        json.dumps(
            {
                "record_schema": "e303-run1-residual-rms.v1",
                "environment_id": "toy",
                "layer": 1,
                "hook_mode": "block_output",
                "hook_invocations_per_generation": 2,
                "inference": {"num_inference_steps": 2, "guidance_scale": 0.0},
                "residual_rms_l2_by_step": RESIDUAL_RMS,
            }
        ),
        encoding="utf-8",
    )
    return path


@pytest.fixture
def setup(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    sae_checkpoint: Callable[[SAEType, str], Path],
    kit: SimpleNamespace,
) -> SimpleNamespace:
    adapter = TracingToyAdapter()
    batch_calls: list[tuple[str, dict[str, Any]]] = []
    shared = generation.generate_relative_l2_decoder_batch

    def spy(owner: str) -> Callable[..., Any]:
        def call(*args: Any, **kwargs: Any) -> Any:
            batch_calls.append((owner, kwargs))
            return shared(*args, **kwargs)

        return call

    monkeypatch.setattr(generate, "load_adapter", lambda _environment: adapter)
    monkeypatch.setattr(generate, "SiglipTextEncoder", FakeTextEncoder)
    monkeypatch.setattr(generate, "_HIDDEN_WIDTH", HIDDEN)
    monkeypatch.setattr(generate, "generate_relative_l2_decoder_batch", spy("bench"))
    monkeypatch.setattr(steering_run, "get_visual_adapter", lambda _name: adapter)
    monkeypatch.setattr(steering_run, "SiglipTextEncoder", FakeTextEncoder)
    monkeypatch.setattr(steering_run, "generate_relative_l2_decoder_batch", spy("steer"))
    checkpoint = sae_checkpoint("topk", UNIT)
    index = _feature_index(tmp_path, checkpoint)
    cases = [kit.case("color-001-ctx01"), kit.case("color-002-ctx01", target="blue dress")]
    references = tmp_path / "refs"
    boxes = {"color-001-ctx01": (0, 0, 16, 8), "color-002-ctx01": (8, 0, 16, 16)}
    for case in cases:
        _write_mask(ref_dir(references, case.case_id, 0) / "mask_source.png", boxes[case.case_id])
    protocol = tmp_path / "protocol.yaml"
    protocol.write_text(yaml.safe_dump(PROTOCOL), encoding="utf-8")
    return SimpleNamespace(
        adapter=adapter,
        batch_calls=batch_calls,
        checkpoint=checkpoint,
        index=index,
        cases=cases,
        references=references,
        protocol=protocol,
        calibration=_calibration_record(tmp_path / "rms.json"),
        environment=resolve_environment(PROTOCOL, "toy", device="cpu", cache_dir=None, local_files_only=False),
    )


def _rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


RELATIVE_L2_KEYS = (
    "applied_rho",
    "reference_l2_by_step",
    "target_delta_l2_by_step",
    "actual_delta_l2_by_step",
    "relative_l2_error_max",
)


@pytest.mark.parametrize("feature_by", ["query", "feature"])
def test_steer_paper_mode_reproduces_the_benchmark_intervention(
    setup: SimpleNamespace, tmp_path: Path, feature_by: str
) -> None:
    rho = 0.5
    run = tmp_path / "bench"
    generate.generate_sae_conditions(
        PROTOCOL,
        setup.environment,
        setup.cases,
        output_root=run,
        references_root=setup.references,
        seeds=[0],
        unit_id=UNIT,
        checkpoint_path=setup.checkpoint,
        checkpoint_sha256=sha256_file(setup.checkpoint),
        feature_index_path=setup.index,
        feature_index_sha256=sha256_file(setup.index),
        strengths=[rho],
        cache_dir=None,
        local_files_only=True,
        residual_rms_by_step=RESIDUAL_RMS,
    )
    condition = generate.sae_condition_name(UNIT, rho, strategy_token="")
    bench_rows = {row["case_id"]: row for row in _rows(run / "conditions" / condition / "generation.jsonl")}
    ((_, bench_call),) = setup.batch_calls
    (bench_trace,) = setup.adapter.traces

    # The second case: in the benchmark it is row 1 of a batch with the first case, here row 0 of its own batch.
    case = setup.cases[1]
    bench_row = bench_rows[case.case_id]
    assert bench_row["active_mask"] is True
    feature_flags = (
        ["--query", case.target_concept, "--index", str(setup.index)]
        if feature_by == "query"
        else ["--feature", str(bench_row["feature_id"])]
    )
    out = tmp_path / "steer"
    code = main(
        [
            "steer",
            "--protocol",
            str(setup.protocol),
            "--environment",
            "toy",
            "--sae",
            str(setup.checkpoint),
            "--residual-rms",
            str(setup.calibration),
            "--prompt",
            case.source_prompt,
            "--seed",
            "0",
            "--rho",
            str(rho),
            "--mask",
            str(ref_dir(setup.references, case.case_id, 0) / "mask_source.png"),
            "--output-dir",
            str(out),
            "--device",
            "cpu",
            "--no-baseline",
            *feature_flags,
        ]
    )
    assert code == 0
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    (steer_row,) = _rows(out / "manifest.jsonl")
    (_, steer_call) = setup.batch_calls[1]
    steer_trace = setup.adapter.traces[1]

    # Same feature (retrieved like the benchmark), strength, environment and R(t).
    assert summary["feature_id"] == steer_row["feature_id"] == bench_row["feature_id"] == 12
    if feature_by == "query":
        assert summary["retrieval"]["query"] == bench_row["retrieval_query"]
        assert summary["retrieval"]["score"] == bench_row["retrieval_score"]
        assert summary["retrieval"]["index_sha256"] == bench_row["feature_index_sha256"]
    assert summary["residual_rms_by_step"] == RESIDUAL_RMS
    # Identical inputs to the shared batch function for this row.
    bench_index, steer_index = 1, 0
    assert bench_call["prompts"][bench_index] == steer_call["prompts"][steer_index] == case.source_prompt
    assert bench_call["seeds"][bench_index] == steer_call["seeds"][steer_index] == 0
    for key in ("directions", "token_masks", "rho"):
        assert torch.equal(bench_call[key][bench_index], steer_call[key][steer_index]), key
    assert list(bench_call["reference_l2"]) == list(steer_call["reference_l2"]) == RESIDUAL_RMS
    assert bench_call["normalizer"].state_dict().keys() == steer_call["normalizer"].state_dict().keys()
    # Identical hooked block outputs at every step, relative-L2 records and images.
    assert len(bench_trace) == len(steer_trace) == 2
    for bench_step, steer_step in zip(bench_trace, steer_trace, strict=True):
        assert torch.equal(bench_step[bench_index], steer_step[steer_index])
    assert {key: steer_row[key] for key in RELATIVE_L2_KEYS} == {key: bench_row[key] for key in RELATIVE_L2_KEYS}
    bench_image = np.asarray(Image.open(cond_dir(run, condition, case.case_id, 0) / "steered.png"))
    steer_image = np.asarray(Image.open(steer_row["path"]))
    assert np.array_equal(bench_image, steer_image)
    # The steer batch has the environment's fixed shape, padded like the benchmark's.
    assert setup.adapter.calls[1] == [case.source_prompt] * 3


def test_steer_paper_mode_baseline_is_the_unsteered_generation(setup: SimpleNamespace, tmp_path: Path) -> None:
    case = setup.cases[0]
    out = tmp_path / "steer"
    code = main(
        [
            "steer",
            "--protocol",
            str(setup.protocol),
            "--environment",
            "toy",
            "--sae",
            str(setup.checkpoint),
            "--residual-rms",
            str(setup.calibration),
            "--prompt",
            case.source_prompt,
            "--prompt",
            setup.cases[1].source_prompt,
            "--rho",
            "0.1",
            "--rho",
            "1.5",
            "--feature",
            "3",
            "--output-dir",
            str(out),
            "--device",
            "cpu",
        ]
    )

    assert code == 0
    rows = _rows(out / "manifest.jsonl")
    assert [(row["kind"], row["prompt_index"], row.get("rho")) for row in rows] == [
        ("baseline", 0, None),
        ("baseline", 1, None),
        ("steered", 0, 0.1),
        ("steered", 1, 0.1),
        ("steered", 0, 1.5),
        ("steered", 1, 1.5),
    ]
    unsteered = setup.adapter.generate_images(
        [case.source_prompt],
        {"num_inference_steps": 2},
        generator=[torch.Generator().manual_seed(0)],
        output_type="pil",
    ).value[0]
    assert np.array_equal(np.asarray(Image.open(rows[0]["path"])), np.asarray(unsteered))
    for row in rows[2:]:
        # Without --mask every token is steered, at rho * R(t) per step.
        assert row["target_delta_l2_by_step"] == pytest.approx([row["rho"] * value for value in RESIDUAL_RMS])
        assert row["actual_delta_l2_by_step"] == pytest.approx(row["target_delta_l2_by_step"], rel=1e-5)
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert (summary["mode"], summary["seed"], summary["mask"], summary["image_count"]) == ("relative_l2", 0, None, 6)


def test_steer_paper_mode_rejects_a_mask_without_two_tokens(setup: SimpleNamespace, tmp_path: Path) -> None:
    mask = tmp_path / "small.png"
    _write_mask(mask, (0, 0, 8, 8))  # one of the four tokens

    with pytest.raises(ValueError, match="selects 1 of 4 tokens"):
        main(
            [
                "steer",
                "--protocol",
                str(setup.protocol),
                "--environment",
                "toy",
                "--sae",
                str(setup.checkpoint),
                "--residual-rms",
                str(setup.calibration),
                "--prompt",
                "p",
                "--rho",
                "0.1",
                "--feature",
                "3",
                "--mask",
                str(mask),
                "--output-dir",
                str(tmp_path / "out"),
            ]
        )
