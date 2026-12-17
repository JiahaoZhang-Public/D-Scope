from __future__ import annotations

import sys
import types

import pytest
import torch

from dscope.sae.checkpoint import (
    load_checkpoint,
    parse_hf_checkpoint_uri,
    resolve_checkpoint_path,
)
from dscope.train.streams import DoubleBufferActivationStream
from dscope.train.trainer import SAETrainer, SAETrainerConfig


def make_stream(seed: int = 0) -> DoubleBufferActivationStream:
    generator = torch.Generator()
    generator.manual_seed(seed)

    def producer() -> torch.Tensor:
        return torch.randn(4, 3, 6, generator=generator)

    return DoubleBufferActivationStream(producer, buffer_tokens=16, seed=seed, shuffle=True)


def test_trainer_runs_and_checkpoint_loads(tmp_path) -> None:
    trainer = SAETrainer(
        SAETrainerConfig(
            input_dim=6,
            expansion_factor=2,
            top_k=2,
            examples_until_dead=16,
            lr=1e-3,
            device="cpu",
        ),
    )

    metrics = trainer.train_steps(make_stream(), steps=3, batch_size_tokens=8)
    checkpoint_path = tmp_path / "sae_checkpoint.pt"
    trainer.save(
        str(checkpoint_path),
        metadata={
            "model_name": "synthetic",
            "activation_source": "synthetic",
            "hook_name": "fake",
        },
    )

    loaded = load_checkpoint(checkpoint_path)

    assert len(metrics) == 3
    assert metrics[-1]["tokens_seen"] == 24
    assert metrics[-1]["sae_tokens_per_second"] > 0
    assert metrics[-1]["end_to_end_tokens_per_second"] > 0
    assert metrics[-1]["device_peak_memory_allocated_bytes"] == 0
    assert checkpoint_path.exists()
    assert loaded.metadata["model_name"] == "synthetic"
    assert loaded.trainer_state["steps_completed"] == 3
    assert loaded.sae.config.input_dim == 6


def test_bf16_compute_requires_gpu() -> None:
    with pytest.raises(RuntimeError, match="BF16 SAE compute"):
        SAETrainer(
            SAETrainerConfig(
                input_dim=6,
                expansion_factor=2,
                top_k=2,
                compute_dtype="bf16",
                device="cpu",
            )
        )


def test_fused_optimizer_requires_gpu() -> None:
    with pytest.raises(RuntimeError, match="fused AdamW"):
        SAETrainer(
            SAETrainerConfig(
                input_dim=6,
                expansion_factor=2,
                top_k=2,
                optimizer_fused=True,
                device="cpu",
            )
        )


def test_resolve_checkpoint_path_accepts_local_file_or_run_dir(tmp_path) -> None:
    checkpoint = tmp_path / "sae_checkpoint.pt"
    run_dir = tmp_path / "run"

    assert resolve_checkpoint_path(checkpoint) == checkpoint
    assert resolve_checkpoint_path(run_dir) == run_dir / "checkpoints" / "sae_checkpoint.pt"


def test_parse_hf_checkpoint_uri() -> None:
    ref = parse_hf_checkpoint_uri("hf://example-org/d-scope-sana-sprint-visual-saes@v1/layer_14/sae_checkpoint.pt")

    assert ref.repo_id == "example-org/d-scope-sana-sprint-visual-saes"
    assert ref.revision == "v1"
    assert ref.filename == "layer_14/sae_checkpoint.pt"
    assert ref.repo_type is None


def test_resolve_checkpoint_path_downloads_hf_uri(monkeypatch, tmp_path) -> None:
    downloaded = tmp_path / "downloaded.pt"
    calls: list[dict[str, object]] = []

    def fake_hf_hub_download(**kwargs: object) -> str:
        calls.append(kwargs)
        return str(downloaded)

    fake_module = types.SimpleNamespace(hf_hub_download=fake_hf_hub_download)
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_module)

    resolved = resolve_checkpoint_path("hf://dataset/owner/repo@main/layer_00/sae_checkpoint.pt")

    assert resolved == downloaded
    assert calls == [
        {
            "repo_id": "owner/repo",
            "filename": "layer_00/sae_checkpoint.pt",
            "revision": "main",
            "repo_type": "dataset",
        }
    ]


def test_mean_center_initializes_sae_activation_bias() -> None:
    trainer = SAETrainer(
        SAETrainerConfig(
            input_dim=3,
            expansion_factor=2,
            top_k=2,
            normalization_type="mean_center",
            normalization_center="mean",
            device="cpu",
        ),
    )
    x = torch.tensor([[1.0, 2.0, 5.0], [3.0, 6.0, 7.0]])

    stats = trainer.fit_input_statistics(x)

    assert torch.allclose(trainer.sae.activation_bias, x.mean(dim=0))
    assert stats["outlier_severity_gamma"] is not None
    assert stats["normalization_type"] == "mean_center"


class _FixedStream:
    def __init__(self, batch: dict[str, object]) -> None:
        self.batch = batch

    def next_batch(self, batch_size_tokens: int) -> dict[str, object]:
        assert batch_size_tokens == 8
        return self.batch


def test_trainer_logs_sparsity_metrics_for_vanilla() -> None:
    trainer = SAETrainer(
        SAETrainerConfig(
            input_dim=3,
            sae_type="vanilla_l1",
            expansion_factor=2,
            auxk_coef=0.0,
            sparsity_coefficient=1e-3,
            sparsity_warmup_steps=2,
            lr=1e-3,
            device="cpu",
        )
    )
    batch: dict[str, object] = {"x": torch.randn(8, 3), "metadata": {}}

    first = trainer.train_steps(_FixedStream(batch), steps=1, batch_size_tokens=8)[0]
    second = trainer.train_steps(_FixedStream(batch), steps=1, batch_size_tokens=8)[0]

    assert first["sae_type"] == "vanilla_l1"
    assert first["mean_l0"] >= 0
    assert first["effective_sparsity_coefficient"] == 5e-4
    assert second["effective_sparsity_coefficient"] == 1e-3
