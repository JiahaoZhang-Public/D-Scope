"""The decoder-direction steering run behind ``dscope steer``."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
import torch
from PIL import Image
from torch import Tensor, nn

from dscope.models import AdapterBatch
from dscope.sae.checkpoint import save_checkpoint
from dscope.sae.normalize import ActivationNormalizer, NormalizerConfig
from dscope.sae.topk import TopKSAE, TopKSAEConfig
from dscope.steering import run as steering_run
from dscope.steering.run import (
    compact_trainer_state,
    decoder_direction_for_feature,
    json_safe,
    load_prompt_file,
    resolve_hook_spec,
    resolve_prompts,
    run_decoder_direction_steering,
    sanitize_alpha,
    scale_alphas,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
RESID_HOOKS = REPO_ROOT / "configs" / "hooks" / "sana_visual_resid_all.yaml"


def test_load_prompt_file_supports_text_and_jsonl(tmp_path: Path) -> None:
    text_path = tmp_path / "prompts.txt"
    text_path.write_text("a red cube\n\nblue sky\n", encoding="utf-8")
    jsonl_path = tmp_path / "prompts.jsonl"
    jsonl_path.write_text(json.dumps({"prompt": "green grass"}) + "\n", encoding="utf-8")

    assert load_prompt_file(text_path) == ["a red cube", "blue sky"]
    assert load_prompt_file(jsonl_path) == ["green grass"]


def test_resolve_prompts_requires_at_least_one_prompt() -> None:
    assert resolve_prompts(inline_prompts=["a", "b"], prompt_file=None) == ["a", "b"]
    with pytest.raises(ValueError, match="--prompt"):
        resolve_prompts(inline_prompts=None, prompt_file=None)


def test_resolve_hook_spec_ignores_config_hook_name_for_layer_override(tmp_path: Path) -> None:
    hooks_path = tmp_path / "hooks.yaml"
    hooks_path.write_text(
        """
hook_template:
  name: block_{layer:02d}_resid_post
  module_path: transformer_blocks.{layer}
  activation_type: visual_resid_post
  io: output
""",
        encoding="utf-8",
    )

    spec = resolve_hook_spec(
        {
            "activation": {
                "hooks": str(hooks_path),
                "layer": 0,
                "hook_name": "block_00_resid_post",
            }
        },
        layer=12,
        hook_name=None,
    )

    assert spec.name == "block_12_resid_post"
    assert spec.module_path == "transformer_blocks.12"


def test_scale_alphas_uses_checkpoint_activation_statistics() -> None:
    metadata = {
        "input_statistics": {
            "activation_std_norm": 105.25,
            "activation_mean_norm": 262.4,
        }
    }

    raw_alphas, scale_value = scale_alphas([0.1, -0.25], metadata, alpha_scale="activation_std_norm")

    assert scale_value == 105.25
    assert raw_alphas == [10.525, -26.3125]


def test_sanitize_alpha_is_filesystem_stable() -> None:
    assert sanitize_alpha(-3.5) == "neg_3p5"
    assert sanitize_alpha(0.001) == "0p001"


def test_json_safe_converts_tensors_for_summary() -> None:
    payload = {
        "small": torch.tensor([1, 2]),
        "large": torch.zeros(64),
        "nested": [{"value": torch.tensor(3.0)}],
    }

    converted = json_safe(payload)

    assert converted["small"] == [1, 2]
    assert converted["large"] == {"type": "tensor", "shape": [64], "dtype": "torch.float32"}
    assert converted["nested"][0]["value"] == 3.0
    json.dumps(converted)


def test_compact_trainer_state_keeps_final_metrics_only() -> None:
    trainer_state = {
        "steps_completed": 2,
        "tokens_seen": 8,
        "dead_tracker": {"last_active_at": torch.arange(64)},
        "metrics": [{"step": 1, "loss": 3.0}, {"step": 2, "loss": 2.0}],
    }

    compact = compact_trainer_state(trainer_state)

    assert compact["steps_completed"] == 2
    assert compact["metrics_count"] == 2
    assert compact["final_metrics"] == {"step": 2, "loss": 2.0}
    assert "metrics" not in compact
    assert compact["dead_tracker"]["last_active_at"]["shape"] == [64]
    json.dumps(compact)


# ---------------------------------------------------------------------------
# A whole run on CPU with a fake visual adapter.
# ---------------------------------------------------------------------------


def _save_toy_checkpoint(path: Path, *, normalization: str = "none") -> TopKSAE:
    torch.manual_seed(0)
    sae = TopKSAE(TopKSAEConfig(input_dim=2, expansion_factor=2, top_k=1))
    normalizer = ActivationNormalizer(NormalizerConfig(type=normalization))  # type: ignore[arg-type]
    normalizer.fit(torch.randn(16, 2))
    save_checkpoint(
        path,
        sae=sae,
        normalizer=normalizer,
        metadata={"input_statistics": {"activation_std_norm": 2.0}},
        trainer_state={"steps_completed": 1, "metrics": [{"step": 1, "loss": 1.0}]},
    )
    return sae


@dataclass
class _FakeVisualAdapter:
    """One identity block; each generation records the block output it produced."""

    device: torch.device = field(default_factory=lambda: torch.device("cpu"))
    config: dict[str, Any] = field(default_factory=dict)
    block_outputs: list[Tensor] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.transformer = nn.Module()
        self.transformer.transformer_blocks = nn.ModuleList([nn.Identity()])

    def load(self, config: dict[str, Any]) -> None:
        self.config = dict(config)

    def visual_transformer(self) -> nn.Module:
        return self.transformer

    def generate_images(self, prompts: list[str], inference: dict[str, Any], **kwargs: Any) -> AdapterBatch:
        assert kwargs["output_type"] == "pil"
        x = torch.randn(len(prompts), 3, 2, generator=kwargs["generator"])
        out = self.transformer.transformer_blocks[0](x)
        self.block_outputs.append(out)
        return AdapterBatch(value=[Image.new("L", (2, 2), int(abs(float(row.sum())) * 10) % 256) for row in out])


def test_run_adds_scaled_decoder_direction_to_every_token(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    checkpoint = tmp_path / "sae.pt"
    sae = _save_toy_checkpoint(checkpoint)
    adapter = _FakeVisualAdapter()
    monkeypatch.setattr(steering_run, "get_visual_adapter", lambda name: adapter)
    config = {
        "model": {"type": "toy"},
        "activation": {"hooks": str(RESID_HOOKS), "layer": 0},
        "inference": {"seed": 3},
        "runtime": {"device": "cpu"},
    }
    run_dir = tmp_path / "run"

    summary = run_decoder_direction_steering(
        config,
        checkpoint_path=checkpoint,
        feature_id=1,
        alphas=[0.5, -1.0],
        prompts=["a cat"],
        output_dir=run_dir,
        alpha_scale="std_norm",
    )

    direction = sae.decoder_directions()[1].float()
    baseline, plus, minus = adapter.block_outputs
    torch.testing.assert_close(plus - baseline, (1.0 * direction).expand_as(baseline))
    torch.testing.assert_close(minus - baseline, (-2.0 * direction).expand_as(baseline))
    assert adapter.config["device"] == "cpu"
    assert summary["alphas"] == [1.0, -2.0]
    assert summary["alpha_scale_value"] == 2.0
    assert summary["seed"] == 3
    assert summary["hook"]["module_path"] == "transformer_blocks.0"
    assert summary["trainer_state"]["metrics_count"] == 1
    assert summary["image_count"] == 3
    rows = [json.loads(line) for line in (run_dir / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [row["kind"] for row in rows] == ["baseline", "steered", "steered"]
    assert sorted(path.name for path in (run_dir / "images").iterdir()) == [
        "baseline_000000.png",
        "feature_00001_alpha_1_000000.png",
        "feature_00001_alpha_neg_2_000000.png",
    ]
    assert json.loads((run_dir / "summary.json").read_text(encoding="utf-8")) == summary
    assert (run_dir / "config.yaml").is_file()
    assert (run_dir / "git_commit.txt").is_file()


def test_normalized_checkpoints_need_an_explicit_opt_in(tmp_path: Path) -> None:
    checkpoint = tmp_path / "sae.pt"
    _save_toy_checkpoint(checkpoint, normalization="rms")

    with pytest.raises(ValueError, match="--allow-normalized-direction"):
        decoder_direction_for_feature(checkpoint, feature_id=0)
    direction, _, _ = decoder_direction_for_feature(checkpoint, feature_id=0, allow_normalized_direction=True)
    assert direction.shape == (2,)
