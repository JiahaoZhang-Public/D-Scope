"""UnlearnCanvas UA / IRA / CRA and the object-sweep selection."""

from __future__ import annotations

import pytest

from dscope.applications.suppression.metrics import (
    aggregate_unlearncanvas_metrics,
    compute_object_sweep_metric_row,
    compute_unlearncanvas_metric_row,
    select_object_hyperparameters,
)
from dscope.applications.suppression.prompts import UNLEARNCANVAS_OBJECTS, UNLEARNCANVAS_STYLES


def test_unlearncanvas_metrics_use_ua_ira_cra_definitions() -> None:
    style_accuracy = {style: 0.8 for style in UNLEARNCANVAS_STYLES}
    style_accuracy["Cubism"] = 0.25
    object_accuracy = {name: 0.6 for name in UNLEARNCANVAS_OBJECTS}

    row = compute_unlearncanvas_metric_row(
        target_concept="Cubism",
        concept_kind="style",
        concept_accuracy=style_accuracy,
        cross_domain_accuracy=object_accuracy,
    )

    assert row.ua == pytest.approx(0.75)
    assert row.ira == pytest.approx(0.8)
    assert row.cra == pytest.approx(0.6)
    summary = aggregate_unlearncanvas_metrics([row])
    assert summary["n_concepts"] == 1
    assert "mean_fid" not in summary


def test_object_sweep_metric_uses_only_object_ua_and_ira() -> None:
    accuracy = {name: 0.75 for name in UNLEARNCANVAS_OBJECTS}
    accuracy["Cats"] = 0.2

    row = compute_object_sweep_metric_row(
        target_concept="Cats",
        percentile=99.999,
        multiplier=-10.0,
        object_accuracy=accuracy,
    )

    assert row.ua == pytest.approx(0.8)
    assert row.ira == pytest.approx(0.75)


def test_object_sweep_selection_keeps_the_first_best_row() -> None:
    rows = []
    for name in UNLEARNCANVAS_OBJECTS:
        for multiplier in (-1.0, -5.0):
            accuracy = {other: 1.0 for other in UNLEARNCANVAS_OBJECTS}
            accuracy[name] = 0.5
            rows.append(
                compute_object_sweep_metric_row(
                    target_concept=name, percentile=99.0, multiplier=multiplier, object_accuracy=accuracy
                )
            )

    selected = select_object_hyperparameters(rows)

    assert {row.multiplier for row in selected.values()} == {-1.0}
    with pytest.raises(ValueError, match="missing objects"):
        select_object_hyperparameters(rows[:2])
