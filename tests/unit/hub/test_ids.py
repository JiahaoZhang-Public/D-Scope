"""Experiment-unit and artifact IDs (ported from the legacy contract tests)."""

from __future__ import annotations

import pytest

from dscope.hub.ids import (
    ExperimentUnitId,
    make_artifact_id,
    validate_artifact_id,
    validate_experiment_id,
    validate_unit_id,
)


def test_unit_id_round_trip_and_canonical_order() -> None:
    unit = ExperimentUnitId.from_components(
        "E101",
        {"seed": 0, "lr": "3e-5", "variant": "mean-center-auxk", "layer": 14, "model": "sana-sprint"},
    )

    assert str(unit) == "E101::model=sana-sprint::layer=14::variant=mean-center-auxk::lr=3e-5::seed=0"
    assert validate_unit_id(str(unit), required_components=("model", "layer", "lr")) == unit


def test_unit_id_parse_keeps_order_and_canonical_sorts_it() -> None:
    unit = ExperimentUnitId.parse("E101::sae=topk::zeta=x::model=sana-sprint::layer=14")

    assert str(unit.canonical()) == "E101::model=sana-sprint::layer=14::sae=topk::zeta=x"
    assert unit.as_dict() == {"sae": "topk", "zeta": "x", "model": "sana-sprint", "layer": "14"}


@pytest.mark.parametrize("value", ["RQ1", "E01", "E001", "E1000", "e101"])
def test_invalid_experiment_ids_are_rejected(value: str) -> None:
    with pytest.raises(ValueError):
        validate_experiment_id(value)


def test_invalid_or_incomplete_unit_ids_are_rejected() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        validate_unit_id("E101::model=sana::model=nitro")
    with pytest.raises(ValueError, match="missing required"):
        validate_unit_id("E101::model=sana", required_components=("layer",))
    with pytest.raises(ValueError, match="invalid unit component key"):
        validate_unit_id("E101::Model=sana")
    with pytest.raises(ValueError, match="at least one component"):
        validate_unit_id("E101")


def test_artifact_ids_are_deterministic_and_typed() -> None:
    first = make_artifact_id("sae", {"unit_id": "E101::model=sana-sprint", "seed": 0})
    second = make_artifact_id("sae", {"seed": 0, "unit_id": "E101::model=sana-sprint"})

    assert first == second
    assert validate_artifact_id(first, expected_type="sae") == first
    with pytest.raises(ValueError, match="does not match"):
        validate_artifact_id(first, expected_type="annotation")
    with pytest.raises(ValueError, match="finite JSON"):
        make_artifact_id("sae", {"value": float("nan")})
