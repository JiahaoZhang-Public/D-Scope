"""Latent ablation and gated latent scaling through the SAE."""

from __future__ import annotations

import pytest
import torch
from PIL import Image, ImageDraw
from torch import nn

from dscope.hooks import HookSpec
from dscope.sae.factory import SAEModel, build_sae
from dscope.sae.normalize import ActivationNormalizer, NormalizerConfig
from dscope.sae.topk import TopKSAE, TopKSAEConfig
from dscope.steering.latent import (
    apply_gated_latent_scaling_to_tensor,
    apply_latent_ablation_to_tensor,
    pixel_mask_to_token_mask,
    register_gated_latent_scaling_hook,
    register_latent_ablation_hook,
)


def _sae(dim: int = 4) -> TopKSAE:
    torch.manual_seed(0)
    return TopKSAE(TopKSAEConfig(input_dim=dim, expansion_factor=2, top_k=2))


def _raw_normalizer() -> ActivationNormalizer:
    return ActivationNormalizer(NormalizerConfig(type="none"))


def _family_sae(sae_type: str, dim: int = 4) -> SAEModel:
    torch.manual_seed(0)
    return build_sae(
        sae_type=sae_type,  # type: ignore[arg-type]
        input_dim=dim,
        expansion_factor=2,
        decoder_unit_norm=True,
        top_k=2,
        jumprelu_initial_threshold=1e-3,
    )


def test_pixel_mask_to_token_mask_left_half() -> None:
    image = Image.new("L", (16, 16), 0)
    ImageDraw.Draw(image).rectangle((0, 0, 7, 15), fill=255)  # left half white

    mask = pixel_mask_to_token_mask(image, token_count=4)  # 2x2 grid, row-major

    assert mask.dtype == torch.bool
    assert mask.tolist() == [True, False, True, False]


def test_latent_ablation_preserves_shape() -> None:
    x = torch.randn(1, 4, 4)
    out = apply_latent_ablation_to_tensor(x, sae=_sae(4), normalizer=_raw_normalizer(), feature_id=0)
    assert out.shape == x.shape


def test_latent_ablation_only_edits_masked_tokens() -> None:
    sae = _sae(4)
    normalizer = _raw_normalizer()
    x = torch.randn(1, 4, 4)

    global_out = apply_latent_ablation_to_tensor(x, sae=sae, normalizer=normalizer, feature_id=0)
    mask = torch.tensor([False, True, False, False])
    masked_out = apply_latent_ablation_to_tensor(x, sae=sae, normalizer=normalizer, feature_id=0, token_mask=mask)

    assert torch.allclose(masked_out[:, 0], x[:, 0])  # unmasked tokens untouched
    assert torch.allclose(masked_out[:, 2], x[:, 2])
    assert torch.allclose(masked_out[:, 1], global_out[:, 1])  # masked token matches the global edit


def test_register_latent_ablation_hook_edits_module_output() -> None:
    sae = _sae(4)
    normalizer = _raw_normalizer()
    stub = nn.Module()
    stub.blocks = nn.ModuleList([nn.Identity()])
    spec = HookSpec(name="b", module_path="blocks.0", activation_type="visual_resid_post", io="output")
    x = torch.randn(1, 4, 4)

    handle = register_latent_ablation_hook(stub, spec, sae=sae, normalizer=normalizer, feature_id=0)
    try:
        out = stub.blocks[0](x)
    finally:
        handle.remove()

    expected = apply_latent_ablation_to_tensor(x, sae=sae, normalizer=normalizer, feature_id=0)
    assert torch.allclose(out, expected)


def test_gated_latent_scaling_preserves_original_reconstruction_error() -> None:
    sae = _sae(4)
    normalizer = _raw_normalizer()
    x = torch.randn(1, 3, 4)
    flat = x.reshape(-1, 4)
    original = sae(flat)
    feature_id = int(original.active_feature_indices[0, 0])
    edited_acts = original.acts.clone()
    edited_acts[:, feature_id] = 0.0
    expected = x + (sae.decoder(edited_acts) - original.x_hat).reshape_as(x)

    out = apply_gated_latent_scaling_to_tensor(
        x,
        sae=sae,
        normalizer=normalizer,
        feature_ids=[feature_id],
        thresholds=torch.tensor([-1.0]),
        scaling_factors=torch.tensor([0.0]),
    )

    assert torch.allclose(out, expected)


def test_gated_latent_scaling_hook_respects_token_mask() -> None:
    sae = _sae(4)
    normalizer = _raw_normalizer()
    stub = nn.Module()
    stub.blocks = nn.ModuleList([nn.Identity()])
    spec = HookSpec(name="b", module_path="blocks.0", activation_type="visual_resid_post", io="output")
    x = torch.randn(1, 3, 4)
    feature_id = int(sae(x.reshape(-1, 4)).active_feature_indices[0, 0])
    mask = torch.tensor([False, True, False])

    handle = register_gated_latent_scaling_hook(
        stub,
        spec,
        sae=sae,
        normalizer=normalizer,
        feature_ids=[feature_id],
        thresholds=torch.tensor([-1.0]),
        scaling_factors=torch.tensor([0.0]),
        token_mask=mask,
    )
    try:
        out = stub.blocks[0](x)
    finally:
        handle.remove()

    assert torch.allclose(out[:, 0], x[:, 0])
    assert torch.allclose(out[:, 2], x[:, 2])


@pytest.mark.parametrize("sae_type", ["vanilla_l1", "topk", "jumprelu"])
def test_gated_latent_scaling_supports_every_sae_family(sae_type: str) -> None:
    sae = _family_sae(sae_type)
    x = torch.randn(1, 3, 4)
    output = sae(x.reshape(-1, 4))
    feature_id = int(output.acts.sum(dim=0).argmax())
    edited_acts = output.acts.clone()
    edited_acts[:, feature_id] = 0.0
    expected = x + (sae.decoder(edited_acts) - output.x_hat).reshape_as(x)

    edited = apply_gated_latent_scaling_to_tensor(
        x,
        sae=sae,
        normalizer=_raw_normalizer(),
        feature_ids=[feature_id],
        thresholds=torch.tensor([-1.0]),
        scaling_factors=torch.tensor([0.0]),
    )

    assert edited.shape == x.shape
    assert torch.isfinite(edited).all()
    assert torch.allclose(edited, expected)


def test_layernorm_gated_scaling_maps_delta_back_to_raw_token_geometry() -> None:
    sae = _family_sae("topk")
    x = torch.randn(1, 3, 4) * torch.tensor([1.0, 2.0, 4.0, 8.0])
    normalizer = ActivationNormalizer(NormalizerConfig(type="layernorm_sqrt_d"))
    normalizer.fit(x.reshape(-1, 4))
    model_x = normalizer.transform(x.reshape(-1, 4))
    feature_id = int(sae(model_x).acts.sum(dim=0).argmax())

    edited = apply_gated_latent_scaling_to_tensor(
        x,
        sae=sae,
        normalizer=normalizer,
        feature_ids=[feature_id],
        thresholds=torch.tensor([-1.0]),
        scaling_factors=torch.tensor([0.0]),
    )

    assert torch.isfinite(edited).all()
    assert edited.mean(dim=-1) == pytest.approx(x.mean(dim=-1), abs=1e-5)
    assert edited.std(dim=-1, unbiased=False) == pytest.approx(x.std(dim=-1, unbiased=False), rel=1e-5)


def test_layernorm_noop_gate_is_identity() -> None:
    sae = _family_sae("topk")
    x = torch.randn(1, 3, 4)
    normalizer = ActivationNormalizer(NormalizerConfig(type="layernorm_sqrt_d"))
    normalizer.fit(x.reshape(-1, 4))

    edited = apply_gated_latent_scaling_to_tensor(
        x,
        sae=sae,
        normalizer=normalizer,
        feature_ids=[0],
        thresholds=torch.tensor([1e30]),
        scaling_factors=torch.tensor([0.0]),
    )

    assert torch.allclose(edited, x, atol=1e-5, rtol=1e-5)
