from __future__ import annotations

import pytest
import torch

from dscope.sae.normalize import ActivationNormalizer, NormalizerConfig


def test_mean_scalar_normalizer_round_trips() -> None:
    x = torch.randn(32, 8)
    normalizer = ActivationNormalizer(NormalizerConfig(type="mean_scalar_norm"))

    normalizer.fit(x)
    restored = normalizer.inverse(normalizer.transform(x))

    assert normalizer.n_samples == 32
    assert torch.allclose(restored, x, atol=1e-5)


def test_none_normalizer_is_identity() -> None:
    x = torch.randn(4, 3)
    normalizer = ActivationNormalizer(NormalizerConfig(type="none"))

    assert torch.allclose(normalizer.transform(x), x)
    assert torch.allclose(normalizer.inverse(x), x)


def test_mean_center_subtracts_dimension_mean_and_round_trips() -> None:
    x = torch.randn(32, 8) + torch.arange(8).float()
    normalizer = ActivationNormalizer(NormalizerConfig(type="mean_center"))

    normalizer.fit(x)
    centered = normalizer.transform(x)
    restored = normalizer.inverse(centered)

    assert torch.allclose(centered.mean(dim=0), torch.zeros(8), atol=1e-6)
    assert torch.allclose(restored, x, atol=1e-6)


def test_fit_records_outlier_severity_gamma() -> None:
    x = torch.tensor([[1.0, 3.0], [3.0, 7.0], [5.0, 11.0]])
    normalizer = ActivationNormalizer(NormalizerConfig(type="none"))

    normalizer.fit(x)
    stats = normalizer.input_statistics()

    mean = x.mean(dim=0)
    std = x.std(dim=0, unbiased=False)
    expected_gamma = mean.norm() / std.norm()
    assert stats["activation_mean_norm"] == pytest.approx(mean.norm().item())
    assert stats["activation_std_norm"] == pytest.approx(std.norm().item())
    assert stats["outlier_severity_gamma"] == pytest.approx(expected_gamma.item())


def test_layernorm_sqrt_d_normalizes_each_token_scale() -> None:
    x = torch.randn(16, 6) * 5.0 + 2.0
    normalizer = ActivationNormalizer(NormalizerConfig(type="layernorm_sqrt_d"))

    transformed = normalizer.transform(x)

    assert torch.allclose(transformed.mean(dim=1), torch.zeros(16), atol=1e-5)
    assert torch.allclose(
        transformed.norm(dim=1),
        torch.full((16,), 6.0),
        atol=1e-4,
    )


def test_layernorm_sqrt_d_inverse_is_not_available() -> None:
    normalizer = ActivationNormalizer(NormalizerConfig(type="layernorm_sqrt_d"))

    with pytest.raises(RuntimeError, match="not invertible"):
        normalizer.inverse(torch.randn(4, 3))


def test_geometric_median_center_is_less_outlier_sensitive_than_mean() -> None:
    x = torch.tensor([[0.0, 0.0], [0.0, 0.0], [12.0, 0.0]])
    mean_normalizer = ActivationNormalizer(NormalizerConfig(type="mean_center"))
    median_normalizer = ActivationNormalizer(
        NormalizerConfig(
            type="mean_center",
            center="geometric_median",
            geometric_median_max_iter=256,
        )
    )

    mean_normalizer.fit(x)
    median_normalizer.fit(x)

    assert mean_normalizer.mean is not None
    assert median_normalizer.mean is not None
    assert mean_normalizer.mean[0].item() == pytest.approx(4.0)
    assert median_normalizer.mean.norm().item() < 1e-3
