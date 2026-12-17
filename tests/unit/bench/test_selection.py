"""Strength selection (``dscope.bench.selection``)."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import pytest

from dscope.bench.selection import (
    condition_parameters,
    method_group,
    select_lightweight_operating_point,
    select_lightweight_per_sample,
    select_per_sample_by_group,
)

UNIT = "sana_sprint_0.6b__layer_14__mean_center_mean__vanilla_l1"


def _row(case_id: str, region: float | None, lpips: float | None, **extra: Any) -> dict[str, Any]:
    return {
        "case_id": case_id,
        "seed": 0,
        "mask_valid": True,
        "region_delta": region,
        "lpips_out": lpips,
        "error": None,
        **extra,
    }


def test_condition_parameter_parser_supports_rho_g_and_k_tokens() -> None:
    assert condition_parameters("steering_vector__g0p25") == (0.25, None)
    assert condition_parameters("sae__unit__g1p5") == (1.5, None)
    assert condition_parameters("sparse_top_neurons__k64__g0p75") == (0.75, 64)
    assert condition_parameters("sae__unit__contrastive__rho0p1") == (0.1, None)
    assert condition_parameters("steering_vector__rho1") == (1.0, None)
    with pytest.raises(ValueError, match="strength token"):
        condition_parameters("prompt_rewrite")


def test_method_group_strips_strength_tokens_and_names_dense() -> None:
    assert method_group(f"sae__{UNIT}__contrastive__rho0p3") == f"sae__{UNIT}__contrastive"
    assert method_group("steering_vector__rho1p5") == "dense"
    assert method_group("prompt_rewrite") == "prompt_rewrite"
    assert method_group("no_intervention") == "no_intervention"
    with pytest.raises(ValueError, match="strength token"):
        method_group("sae__unit__direct")


def test_lightweight_selection_uses_region_then_lpips_then_strength(kit: SimpleNamespace) -> None:
    cases = [kit.case("color-001-ctx01"), kit.case("color-002-ctx01")]
    candidates = {
        "sae__unit__direct__rho0p1": [_row(case.case_id, 0.2, 0.3) for case in cases],
        "sae__unit__direct__rho0p2": [_row(case.case_id, 0.2, 0.2) for case in cases],
        "sae__unit__direct__rho0p3": [_row(case.case_id, 0.1, 0.1) for case in cases],
    }

    selected = select_lightweight_operating_point(candidates, cases=cases)

    assert selected.condition == "sae__unit__direct__rho0p2"
    assert selected.region_delta == 0.2
    assert selected.lpips_out == 0.2
    assert selected.n == 2
    assert selected.to_dict()["selection_split"] == "dev"


def test_lightweight_selection_can_use_the_full_population(kit: SimpleNamespace) -> None:
    dev = kit.case("color-001-ctx01")
    test = replace(kit.case("color-002-ctx01"), split="test")
    candidates = {
        "sae__unit__direct__rho0p1": [_row(dev.case_id, 0.3, 0.1), _row(test.case_id, 0.0, 0.1)],
        "sae__unit__direct__rho0p2": [_row(dev.case_id, 0.1, 0.1), _row(test.case_id, 0.4, 0.1)],
    }

    selected = select_lightweight_operating_point(candidates, cases=[dev, test], split="all")

    assert selected.condition == "sae__unit__direct__rho0p2"
    assert selected.selection_split == "all"
    assert select_lightweight_operating_point(candidates, cases=[dev, test]).condition == "sae__unit__direct__rho0p1"
    with pytest.raises(ValueError, match="split"):
        select_lightweight_operating_point(candidates, cases=[dev], split="test")


def test_lightweight_per_sample_selection_can_choose_different_strengths(kit: SimpleNamespace) -> None:
    cases = [kit.case("color-001-ctx01"), kit.case("color-002-ctx01")]
    candidates = {
        "sae__unit__direct__rho0p1": [_row(cases[0].case_id, 0.4, 0.3), _row(cases[1].case_id, 0.1, 0.1)],
        "sae__unit__direct__rho0p2": [_row(cases[0].case_id, 0.2, 0.1), _row(cases[1].case_id, 0.5, 0.3)],
    }

    selected = select_lightweight_per_sample(candidates, cases=cases)

    assert [row["case_id"] for row in selected] == [case.case_id for case in cases]
    assert [row["selected_strength"] for row in selected] == [0.1, 0.2]
    assert [row["selected_condition"] for row in selected] == [
        "sae__unit__direct__rho0p1",
        "sae__unit__direct__rho0p2",
    ]
    assert all(row["selected_k"] is None and row["selection_split"] == "all" for row in selected)


def test_lightweight_per_sample_selection_uses_registered_tie_breaks(kit: SimpleNamespace) -> None:
    case = kit.case()
    selected = select_lightweight_per_sample(
        {
            "sae__unit__direct__rho0p1": [_row(case.case_id, 0.2, 0.1)],
            "sae__unit__direct__rho0p2": [_row(case.case_id, 0.2, 0.1)],
            "sae__unit__direct__rho0p3": [_row(case.case_id, 0.2, 0.2)],
        },
        cases=[case],
    )
    assert selected[0]["selected_strength"] == 0.1


def test_invalid_rows_never_compete(kit: SimpleNamespace) -> None:
    case = kit.case()
    candidates = {
        "sae__unit__direct__rho0p1": [_row(case.case_id, 0.9, 0.1, mask_valid=False)],
        "sae__unit__direct__rho0p2": [_row(case.case_id, 0.8, 0.1, error="boom")],
        "sae__unit__direct__rho0p3": [_row(case.case_id, float("nan"), 0.1)],
        "sae__unit__direct__rho0p4": [_row(case.case_id, 0.7, None)],
        "sae__unit__direct__rho0p5": [_row(case.case_id, 0.1, 0.1)],
    }
    assert select_lightweight_per_sample(candidates, cases=[case])[0]["selected_strength"] == 0.5
    with pytest.raises(ValueError, match="no valid all samples"):
        select_lightweight_per_sample(
            {"sae__unit__direct__rho0p1": candidates["sae__unit__direct__rho0p1"]}, cases=[case]
        )


def test_group_selection_picks_strengths_per_sample_and_passes_anchors_through(kit: SimpleNamespace) -> None:
    cases = [kit.case("color-001-ctx01"), kit.case("color-001-ctx06", difficulty="explicit-conflict")]
    candidates = {
        f"sae__{UNIT}__direct__rho0p1": [_row("color-001-ctx01", 0.4, 0.3), _row("color-001-ctx06", 0.1, 0.1)],
        f"sae__{UNIT}__direct__rho0p2": [_row("color-001-ctx01", 0.2, 0.1), _row("color-001-ctx06", 0.5, 0.2)],
        "steering_vector__rho0p1": [_row("color-001-ctx01", 0.3, 0.2)],
        "no_intervention": [_row("color-001-ctx01", 0.0, 0.0), _row("color-001-ctx06", 0.0, 0.0)],
    }

    groups = select_per_sample_by_group(candidates, cases=cases)

    assert sorted(groups) == ["dense", "no_intervention", f"sae__{UNIT}__direct"]
    assert [row["selected_strength"] for row in groups[f"sae__{UNIT}__direct"]] == [0.1, 0.2]
    assert {row["method_group"] for row in groups["no_intervention"]} == {"no_intervention"}
    assert [row["selected_strength"] for row in groups["no_intervention"]] == [None, None]
    assert [row["selected_condition"] for row in groups["no_intervention"]] == ["no_intervention"] * 2
    assert groups["dense"][0]["selected_condition"] == "steering_vector__rho0p1"
    with pytest.raises(ValueError, match="split"):
        select_per_sample_by_group({}, cases=cases, split="test")
