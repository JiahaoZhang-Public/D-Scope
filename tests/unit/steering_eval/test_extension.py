from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch
from scripts.steering_eval.common import image_key
from scripts.steering_eval.extension_math import pool_one_image, seed_summary, select_one_feature, timing_steps
from scripts.steering_eval.pilot_api import make_payload, validate_output


def test_seed_std_is_over_case_means_and_uses_sample_denominator():
    frame = pd.DataFrame(
        [
            {"method": "m", "case_id": str(case), "seed": seed, "value": seed + delta}
            for seed in (0, 1, 2)
            for case, delta in enumerate((-100, 100))
        ]
    )
    row = seed_summary(frame, ["method"], ["value"]).iloc[0]
    assert row["mean"] == pytest.approx(1)
    assert row["std"] == pytest.approx(1)
    assert row["common_cases"] == 2


def test_seed_summary_drops_incomplete_case_not_just_missing_row():
    frame = pd.DataFrame(
        [{"method": "m", "case_id": "a", "seed": s, "x": float(s)} for s in (0, 1, 2)]
        + [{"method": "m", "case_id": "b", "seed": s, "x": 1000.0} for s in (0, 1)]
    )
    row = seed_summary(frame, ["method"], ["x"]).iloc[0]
    assert row["mean"] == 1 and row["common_cases"] == 1
    assert row["available_seed_0"] == 2


def test_infinite_psnr_has_no_fabricated_finite_std():
    frame = pd.DataFrame([{"method": "m", "case_id": "a", "seed": s, "x": np.inf} for s in (0, 1, 2)])
    row = seed_summary(frame, ["method"], ["x"]).iloc[0]
    assert np.isinf(row["mean"]) and np.isnan(row["std"])


def test_rie_selection_uses_full_mass_and_one_signed_coordinate():
    source = torch.tensor([6.0, 3.0, 1.0])
    desired = torch.tensor([1.0, 4.0, 5.0])
    ids = torch.tensor([1, 0])
    fid, sign, score = select_one_feature(source, desired, ids, signed=False)
    assert (fid, sign) == (1, 1) and score == pytest.approx(0.1)
    fid, sign, score = select_one_feature(source, desired, ids, signed=True)
    assert (fid, sign) == (0, -1) and score == pytest.approx(-0.5)
    assert select_one_feature(source * 0, desired, ids, signed=False)[0] == -1


def test_rie_ties_choose_lowest_feature_id():
    source = torch.tensor([1.0, 1.0, 4.0])
    desired = torch.tensor([2.0, 2.0, 2.0])
    assert select_one_feature(source, desired, torch.tensor([1, 0, 2]), signed=False)[0] == 0


def test_all_token_pooling_matches_direct_weighted_sum_and_image_balancing():
    acts = torch.tensor([[4.0, 0.0], [2.0, 3.0], [0.0, 1.0]])
    vectors = torch.eye(3)
    maximum, total, balanced = pool_one_image(acts, vectors)
    torch.testing.assert_close(maximum, torch.tensor([[4.0, 0, 0], [0, 3.0, 0]]))
    torch.testing.assert_close(total, acts.T)
    torch.testing.assert_close(balanced, acts.T * torch.tensor([4 / 6, 3 / 4])[:, None])
    torch.testing.assert_close(balanced.sum(1), acts.max(0).values)


def test_pooling_requires_both_frozen_fresh_control_and_allowed_feature_ids():
    from scripts.steering_eval.extension_math import common_pool_mask

    ids = torch.tensor([0, 1, 2, 3, 14251])
    acts = torch.ones(5, 64)
    acts[0, 63] = 0
    keep = common_pool_mask(ids, acts, torch.tensor([0, 1, 2, 14251]), torch.tensor([0, 1, 3]))
    assert ids[keep].tolist() == [1]


def test_timing_uses_execution_calls_and_equal_width_windows():
    assert timing_steps("early", 20) == {0}
    assert timing_steps("middle", 20) == {9}
    assert timing_steps("late", 20) == {19}
    assert all(len(timing_steps(name, 20)) == 5 for name in ("early_window", "middle_window", "late_window"))
    assert timing_steps("all", 2) == {0, 1}
    with pytest.raises(ValueError):
        timing_steps("middle", 2)


def test_cache_separates_teacher_timing_mask_and_sign_without_method_labels():
    row = {"unit": "sae", "case_id": "case", "seed": 0, "rho": 0.3, "feature_id": 42}
    assert image_key(row) == image_key({**row, "method": "other"})
    keys = {
        image_key({**row, **change})
        for change in [
            {},
            {"environment": "sana_teacher_default"},
            {"schedule": "early"},
            {"mask_id": "sam2"},
            {"direction_sign": -1},
        ]
    }
    assert len(keys) == 5
    teacher = {**row, "environment": "sana_teacher_default"}
    assert image_key({**teacher, "rms_prompts": 16}) != image_key({**teacher, "rms_prompts": 200})


def test_feature_card_payload_is_blinded_and_has_separate_dimensions(tmp_path):
    payload = make_payload(
        {"purpose": "card", "query": "red dress", "reference": "dress", "images": []}, "model", tmp_path
    )
    assert payload["response_format"]["type"] == "json_schema"
    assert "English" in payload["messages"][0]["content"]
    answer = {"attribute_support": 2, "reference_support": 0, "evidence_consistency": 2, "explanation": "Red patches."}
    validate_output(answer, "card")
    with pytest.raises(ValueError):
        validate_output({**answer, "attribute_support": True}, "card")


def test_temporal_hook_has_zero_off_window_deltas_and_preserves_per_row_seeds():
    from types import SimpleNamespace

    from scripts.steering_eval.temporal_generation import generate_timed
    from torch import nn

    from dscope.hooks import HookSpec
    from dscope.sae.normalize import ActivationNormalizer, NormalizerConfig

    network = nn.Module()
    network.blocks = nn.ModuleList([nn.Identity()])
    spec = HookSpec(name="b", module_path="blocks.0", activation_type="visual_resid_post", io="output")
    observed = []

    def generate(prompts, inference, generator, output_type):
        assert [g.initial_seed() for g in generator] == [0, 1, 2]
        for _ in range(inference["num_inference_steps"]):
            observed.append(network.blocks[0](torch.zeros(3, 4, 2)))
        return SimpleNamespace(value=[None] * len(prompts))

    adapter = SimpleNamespace(
        device=torch.device("cpu"),
        visual_transformer=lambda: network,
        resolve_visual_hook=lambda *args: spec,
        generate_images=generate,
    )
    env = SimpleNamespace(inference={"num_inference_steps": 20}, uses_cfg=False)
    normalizer = ActivationNormalizer(NormalizerConfig(type="none"))
    normalizer.fit(torch.zeros(3, 2))
    _, reports = generate_timed(
        adapter,
        env,
        prompts=["a"] * 3,
        seeds=[0, 1, 2],
        directions=torch.tensor([[1.0, 0.0]] * 3),
        normalizer=normalizer,
        token_masks=torch.ones(3, 4, dtype=torch.bool),
        rho=torch.tensor([0.3] * 3),
        reference_l2=[2.0] * 20,
        active_steps={9},
    )
    assert len(observed) == 20
    assert all(not value.any() for i, value in enumerate(observed) if i != 9)
    torch.testing.assert_close(observed[9][..., 0], torch.full((3, 4), 0.6))
    assert reports[0]["actual_delta_l2_by_step"][9] == pytest.approx(0.6)


def test_matched_summary_retains_available_case_sensitivity():
    from scripts.steering_eval.extension_report import matched_summary

    rows = [
        {"method": m, "case_id": c, "seed": s, "x": float(s)}
        for m in ("a", "b")
        for c in ("one", "two")
        for s in (0, 1, 2)
    ]
    frame = pd.DataFrame(rows)
    frame.loc[(frame["method"] == "b") & (frame["case_id"] == "two") & (frame["seed"] == 2), "x"] = np.nan
    result = matched_summary(frame, ["x"], ["method"])
    assert set(result["common_cases"]) == {1}
    assert set(result["available_seed_0"]) == {2}


def test_paired_std_uses_seed_means_of_case_matched_differences():
    from scripts.steering_eval.extension_report import paired_seed_summary

    rows = [
        {"method": m, "case_id": c, "seed": s, "x": value + (s if m == "a" else 0)}
        for m in ("a", "b")
        for c, value in [("one", 100.0), ("two", -100.0)]
        for s in (0, 1, 2)
    ]
    result = paired_seed_summary(pd.DataFrame(rows), [("a", "b")], ["x"]).iloc[0]
    assert result["mean"] == 1 and result["std"] == 1 and result["common_cases"] == 2
