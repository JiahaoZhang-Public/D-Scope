from __future__ import annotations

import torch

from dscope.sae.topk import TopKSAE, TopKSAEConfig


def test_topk_default_expansion_factor_is_16() -> None:
    config = TopKSAEConfig(input_dim=4)

    assert config.expansion_factor == 16
    assert config.n_features == 64


def test_topk_sae_forward_uses_configured_sparsity() -> None:
    sae = TopKSAE(TopKSAEConfig(input_dim=4, expansion_factor=3, top_k=2))
    x = torch.randn(5, 4)

    output = sae(x)

    assert output.x_hat.shape == x.shape
    assert output.acts.shape == (5, 12)
    assert output.active_feature_indices.shape == (5, 2)
    assert torch.all((output.acts > 0).sum(dim=1) <= 2)


def test_activation_bias_centers_encoder_and_offsets_decoder() -> None:
    sae = TopKSAE(TopKSAEConfig(input_dim=2, expansion_factor=1, top_k=2))
    with torch.no_grad():
        sae.encoder.weight.copy_(torch.eye(2))
        sae.encoder.bias.zero_()
        sae.decoder.weight.copy_(torch.eye(2))
        sae.initialize_activation_bias(torch.tensor([1.0, 2.0]))

    output = sae(torch.tensor([[3.0, 5.0]]))

    assert torch.allclose(output.preacts, torch.tensor([[2.0, 3.0]]))
    assert torch.allclose(output.x_hat, torch.tensor([[3.0, 5.0]]))


def test_decoder_columns_are_unit_normalized() -> None:
    sae = TopKSAE(TopKSAEConfig(input_dim=4, expansion_factor=2, top_k=2))
    with torch.no_grad():
        sae.decoder.weight.mul_(3.0)

    sae.normalize_decoder_columns()

    norms = sae.decoder.weight.norm(dim=0)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-6)
