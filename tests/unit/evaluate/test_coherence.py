"""Semantic coherence and crop geometry (``dscope.evaluate.coherence``, ``dscope.evaluate.crops``)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import pytest
import torch
from PIL import Image

from dscope.evaluate.coherence import (
    VisualEncoderConfig,
    crop_rule_metadata,
    evaluate_semantic_coherence,
    mean_pairwise_cosine,
    select_unique_image_evidence,
    summarize_feature_scores,
)
from dscope.evaluate.crops import crop_token_patch, infer_square_grid


def _encoder_config(name: str = "dummy") -> VisualEncoderConfig:
    return VisualEncoderConfig(
        name=name,
        model_name=f"example/{name}",
        revision="a" * 40,
        pooling="cls",
        input_size=16,
        device="cpu",
        precision="fp32",
        batch_size=8,
        processor_backend="torchvision",
    )


@dataclass
class _DummyEncoder:
    config: VisualEncoderConfig

    def encode_images(self, images: Sequence[Image.Image]) -> torch.Tensor:
        return torch.tensor([[1.0, 0.0]] * len(images))


class _BoxImage:
    """PIL-like stand-in whose ``crop`` returns the requested box."""

    def __init__(self, width: int, height: int) -> None:
        self.width = width
        self.height = height

    def crop(self, box: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
        return box


def test_visual_encoder_config_requires_full_revision() -> None:
    with pytest.raises(ValueError, match="40-character"):
        VisualEncoderConfig(
            name="bad",
            model_name="example/bad",
            revision="main",
            pooling="cls",
            input_size=224,
        )


def test_visual_encoder_config_round_trips_mapping() -> None:
    config = _encoder_config()

    assert VisualEncoderConfig.from_mapping(config.as_dict()) == config


def test_select_unique_image_evidence_deduplicates_and_tracks_missing_features() -> None:
    rows = [
        {
            "feature_index": 0,
            "activation": 3.0,
            "generated_image_id": "image-a",
            "sample_index": 0,
            "token_index": 4,
        },
        {
            "feature_index": 0,
            "activation": 2.0,
            "generated_image_id": "image-a",
            "sample_index": 0,
            "token_index": 5,
        },
        {
            "feature_index": 0,
            "activation": 1.0,
            "generated_image_id": "image-b",
            "sample_index": 1,
            "token_index": 6,
        },
    ]

    evidence = select_unique_image_evidence(rows, top_units=2, feature_count=2)

    assert evidence[0].eligible is True
    assert evidence[0].unique_image_count == 2
    assert [row["token_index"] for row in evidence[0].rows] == [4, 6]
    assert evidence[1].eligible is False
    assert evidence[1].unique_image_count == 0


def test_select_unique_image_evidence_supports_explicit_sampled_ids() -> None:
    rows = [
        {"feature_index": 10, "activation": 2.0, "generated_image_id": "a", "token_index": 1},
        {"feature_index": 10, "activation": 1.0, "generated_image_id": "b", "token_index": 2},
    ]

    evidence = select_unique_image_evidence(rows, top_units=2, feature_indices=[10, 30])

    assert [item.feature_index for item in evidence] == [10, 30]
    assert evidence[0].eligible is True
    assert evidence[1].eligible is False

    with pytest.raises(ValueError, match="mutually exclusive"):
        select_unique_image_evidence(rows, top_units=2, feature_count=31, feature_indices=[10])


def test_mean_pairwise_cosine_is_unweighted_off_diagonal_mean() -> None:
    identical = torch.tensor([[1.0, 0.0]] * 64)
    orthogonal = torch.tensor([[1.0, 0.0], [0.0, 1.0]])

    assert mean_pairwise_cosine(identical) == pytest.approx(1.0)
    assert mean_pairwise_cosine(orthogonal, expected_units=2) == pytest.approx(0.0)


def test_summarize_feature_scores_reports_coverage_without_imputation() -> None:
    summary = summarize_feature_scores({0: 1.0, 1: 0.0, 2: None, 3: None})

    assert summary["feature_count"] == 4
    assert summary["eligible_feature_count"] == 2
    assert summary["eligibility_coverage"] == pytest.approx(0.5)
    assert summary["macro_mean"] == pytest.approx(0.5)


def test_crop_rule_metadata_locks_geometry() -> None:
    metadata = crop_rule_metadata(token_grid=(32, 32), crop_scale=4.0)

    assert metadata["token_order"] == "row_major"
    assert metadata["boundary_policy"] == "clip_to_image_without_padding"
    assert metadata["crop_scale_in_token_cells"] == 4.0


def test_crop_token_patch_maps_grid_token_to_image_box() -> None:
    assert crop_token_patch(_BoxImage(64, 64), 5, grid_shape=(4, 4), crop_scale=1.0) == (16, 16, 32, 32)


def test_locked_crop_rule_clips_boundary_without_padding() -> None:
    corner = crop_token_patch(_BoxImage(1024, 1024), 0, grid_shape=(32, 32), crop_scale=4.0)
    interior = crop_token_patch(_BoxImage(1024, 1024), 16 * 32 + 16, grid_shape=(32, 32), crop_scale=4.0)

    assert corner == (0, 0, 80, 80)
    assert interior == (464, 464, 592, 592)


def test_crop_token_patch_rejects_out_of_grid_tokens() -> None:
    with pytest.raises(ValueError, match="out of range"):
        crop_token_patch(_BoxImage(8, 8), 16, grid_shape=(4, 4))


def test_infer_square_grid() -> None:
    assert infer_square_grid(1024) == (32, 32)
    with pytest.raises(ValueError, match="square"):
        infer_square_grid(30)


def test_evaluate_semantic_coherence_requires_64_unique_images(tmp_path: Path) -> None:
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    rows = []
    for sample_index in range(64):
        path = image_dir / f"{sample_index:06d}.png"
        Image.new("RGB", (16, 16), color=(sample_index, 0, 0)).save(path)
        rows.append(
            {
                "feature_index": 0,
                "activation": float(64 - sample_index),
                "generated_image_id": f"{sample_index:06d}",
                "sample_index": sample_index,
                "token_index": sample_index % 4,
                "image_path": str(path.relative_to(tmp_path)),
            }
        )
        if sample_index < 63:
            rows.append(
                {
                    "feature_index": 1,
                    "activation": float(63 - sample_index),
                    "generated_image_id": f"{sample_index:06d}",
                    "sample_index": sample_index,
                    "token_index": sample_index % 4,
                    "image_path": str(path.relative_to(tmp_path)),
                }
            )

    encoder = _DummyEncoder(_encoder_config())
    feature_rows, summary = evaluate_semantic_coherence(
        rows,
        artifact_root=tmp_path,
        token_grid=(2, 2),
        crop_scale=1.0,
        encoders={"dummy": encoder},
        feature_count=2,
    )

    assert feature_rows[0]["eligible"] is True
    assert feature_rows[0]["scores"]["dummy"] == pytest.approx(1.0)
    assert feature_rows[1]["eligible"] is False
    assert feature_rows[1]["scores"] == {}
    score_summary = summary["encoders"]["dummy"]["score_summary"]
    assert score_summary["eligible_feature_count"] == 1
    assert score_summary["eligibility_coverage"] == pytest.approx(0.5)
