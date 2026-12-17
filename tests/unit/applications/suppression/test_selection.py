"""SAeUron concept specificity, feature selection, gates, scaling factors and gated scaling."""

from __future__ import annotations

import numpy as np
import pytest

from dscope.applications.suppression.intervention import apply_gated_feature_scaling
from dscope.applications.suppression.selection import (
    FeatureSelection,
    all_concept_activation_thresholds,
    concept_specificity,
    concept_specificity_from_dictionary,
    feature_scaling_factors,
    select_concept_features,
    select_top_concept_features,
)


def test_concept_specificity_uses_target_minus_all_other_share() -> None:
    activations = {
        "cat": np.array([[8.0, 2.0], [8.0, 2.0]]),
        "dog": np.array([[2.0, 8.0]]),
        "bird": np.array([[4.0, 6.0]]),
    }

    scores = concept_specificity_from_dictionary(activations, "cat")

    assert scores == pytest.approx([0.5, -0.5])


def test_selection_is_strictly_above_reference_percentile() -> None:
    selection = select_concept_features([0.1, 0.2, 0.3, 0.4], percentile=75.0)

    assert selection.feature_ids == (3,)
    assert selection.threshold == pytest.approx(0.325)
    assert selection.selection_rule == "strict_percentile:75"
    assert FeatureSelection.from_dict(selection.to_dict()) == selection


def test_fixed_top_feature_selection_is_stable_under_ties() -> None:
    assert select_top_concept_features([0.1, 0.4, 0.4, 0.2], count=2) == (1, 2)


def test_gate_uses_all_concept_mean_and_target_scaling_factor() -> None:
    concepts = {
        "cat": np.array([[3.0, 0.0, 6.0], [5.0, 0.0, 8.0]]),
        "dog": np.array([[1.0, 0.0, 2.0], [1.0, 0.0, 4.0]]),
    }
    ids = [0, 2]
    thresholds = all_concept_activation_thresholds(concepts, ids)
    factors = feature_scaling_factors(concepts["cat"], ids, multiplier=-1.0)
    latents = np.array([[2.4, 1.0, 4.9], [2.6, 1.0, 5.1]])

    edited = apply_gated_feature_scaling(latents, ids, thresholds=thresholds, scaling_factors=factors)

    assert thresholds == pytest.approx([2.5, 5.0])
    assert factors == pytest.approx([-4.0, -7.0])
    np.testing.assert_allclose(edited, [[2.4, 1.0, 4.9], [-10.4, 1.0, -35.7]])


def test_invalid_inputs_are_rejected() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        concept_specificity([1.0, -1.0], [1.0, 1.0])
    with pytest.raises(ValueError, match="epsilon"):
        concept_specificity([1.0], [1.0], epsilon=0.0)
    with pytest.raises(ValueError, match="selected no features"):
        select_concept_features([1.0, 1.0], percentile=100.0)
    with pytest.raises(ValueError, match="parallel"):
        apply_gated_feature_scaling(np.ones((2, 3)), [0], thresholds=[0.0, 1.0], scaling_factors=[1.0])
