from __future__ import annotations

import torch

from dscope.sae.checkpoint import load_checkpoint, save_checkpoint
from dscope.sae.jumprelu import JumpReLUSAE, JumpReLUSAEConfig
from dscope.sae.normalize import ActivationNormalizer, NormalizerConfig
from dscope.sae.vanilla import VanillaL1SAE, VanillaL1SAEConfig


def test_vanilla_l1_forward_reports_l1_and_realized_l0() -> None:
    sae = VanillaL1SAE(VanillaL1SAEConfig(input_dim=2, expansion_factor=1))
    with torch.no_grad():
        sae.encoder.weight.copy_(torch.eye(2))
        sae.encoder.bias.zero_()
        sae.decoder.weight.copy_(torch.eye(2))
        sae.decoder.bias.zero_()

    output = sae(torch.tensor([[2.0, -1.0], [1.0, 3.0]]))

    assert torch.equal(output.acts, torch.tensor([[2.0, 0.0], [1.0, 3.0]]))
    assert torch.allclose(output.sparsity_loss, torch.tensor(3.0))
    assert output.active_feature_indices.numel() == 0


def test_jumprelu_forward_and_threshold_ste_are_trainable() -> None:
    sae = JumpReLUSAE(
        JumpReLUSAEConfig(
            input_dim=2,
            expansion_factor=1,
            initial_threshold=0.5,
            bandwidth=0.4,
        )
    )
    with torch.no_grad():
        sae.encoder.weight.copy_(torch.eye(2))
        sae.encoder.bias.zero_()
        sae.decoder.weight.copy_(torch.eye(2))
        sae.decoder.bias.zero_()

    output = sae(torch.tensor([[0.6, 0.4], [1.0, -1.0]]))
    loss = torch.nn.functional.mse_loss(output.x_hat, torch.zeros_like(output.x_hat)) + output.sparsity_loss
    loss.backward()

    assert torch.equal(output.acts, torch.tensor([[0.6, 0.0], [1.0, 0.0]]))
    assert torch.allclose(output.sparsity_loss, torch.tensor(1.0))
    assert sae.log_threshold.grad is not None
    assert torch.isfinite(sae.log_threshold.grad).all()
    assert bool((sae.log_threshold.grad != 0).any())


def test_jumprelu_threshold_can_initialize_to_calibration_l0() -> None:
    torch.manual_seed(0)
    sae = JumpReLUSAE(JumpReLUSAEConfig(input_dim=8, expansion_factor=4, initial_l0=3))
    x = torch.randn(256, 8)

    threshold = sae.initialize_threshold_for_l0(x, target_l0=3, max_tokens=256)
    output = sae(x)
    realized_l0 = float((output.acts > 0).sum(dim=-1).float().mean())

    assert threshold > 0
    assert 1.0 <= realized_l0 <= 6.0


def test_checkpoint_roundtrip_preserves_each_new_sae_family(tmp_path) -> None:
    normalizer = ActivationNormalizer(NormalizerConfig(type="none"))
    normalizer.fit(torch.randn(8, 3))
    models = [
        VanillaL1SAE(VanillaL1SAEConfig(input_dim=3, expansion_factor=2)),
        JumpReLUSAE(JumpReLUSAEConfig(input_dim=3, expansion_factor=2)),
    ]
    for model in models:
        path = tmp_path / f"{type(model).__name__}.pt"
        save_checkpoint(path, sae=model, normalizer=normalizer, metadata={}, trainer_state={})
        loaded = load_checkpoint(path)
        assert type(loaded.sae) is type(model)
        assert loaded.sae.config.n_features == 6
