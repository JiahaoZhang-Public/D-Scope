from __future__ import annotations

import pytest
import torch

from dscope.train.streams import DoubleBufferActivationStream
from dscope.train.trainer import SAETrainer, SAETrainerConfig

pytestmark = pytest.mark.gpu


def _require_gpu() -> None:
    if not torch.cuda.is_available():
        pytest.skip("training-efficiency test requires a real CUDA or ROCm GPU")
    if not torch.cuda.is_bf16_supported():
        pytest.skip("training-efficiency test requires BF16 support")


def test_bf16_fused_training_and_device_shuffle() -> None:
    _require_gpu()
    device = torch.device("cuda:0")
    generator = torch.Generator(device=device)
    generator.manual_seed(11)

    def producer() -> torch.Tensor:
        return torch.randn(32, 16, device=device, generator=generator)

    stream = DoubleBufferActivationStream(producer, buffer_tokens=32, seed=7, shuffle=True)
    trainer = SAETrainer(
        SAETrainerConfig(
            input_dim=16,
            expansion_factor=4,
            top_k=4,
            auxk_coef=1.0 / 32.0,
            examples_until_dead=32,
            compute_dtype="bf16",
            optimizer_fused=True,
            device=str(device),
        )
    )

    metrics = trainer.train_steps(stream, steps=3, batch_size_tokens=32)

    assert len(metrics) == 3
    assert metrics[-1]["sae_compute_dtype"] == "bf16"
    assert metrics[-1]["optimizer_fused"] is True
    assert metrics[-1]["tokens_seen"] == 96
    assert torch.isfinite(torch.tensor(metrics[-1]["loss"]))
    assert stream._active is not None
    assert stream._active.device == device
    assert str(device) in stream._device_generators
