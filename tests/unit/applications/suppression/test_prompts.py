"""UnlearnCanvas vocabularies and prompt builders."""

from __future__ import annotations

from dscope.applications.suppression.prompts import (
    UNLEARNCANVAS_CLASSIFIER_STYLES,
    UNLEARNCANVAS_OBJECT_SWEEP_STYLES,
    UNLEARNCANVAS_OBJECTS,
    UNLEARNCANVAS_STYLES,
    build_object_sweep_prompts,
    build_style_activation_prompts,
    normalize_anchor_prompt,
    unlearncanvas_generation_batch,
)


def test_vocabularies_follow_the_released_classifier_order() -> None:
    assert len(UNLEARNCANVAS_STYLES) == 50
    assert len(UNLEARNCANVAS_OBJECTS) == 20
    assert len(UNLEARNCANVAS_CLASSIFIER_STYLES) == 51
    assert UNLEARNCANVAS_CLASSIFIER_STYLES[38] == "Seed_Images"
    assert "Winter" not in UNLEARNCANVAS_OBJECT_SWEEP_STYLES


def test_style_activation_prompts_use_first_anchor_per_object() -> None:
    anchors = {name: [f"A {name}.", "ignored"] for name in UNLEARNCANVAS_OBJECTS}

    prompts = build_style_activation_prompts(anchors)

    assert len(prompts) == 50
    assert len(prompts["Cubism"]) == 20
    assert prompts["Cubism"][0] == "A Architectures in Cubism style."


def test_generation_batch_matches_reference_20_styled_plus_20_plain() -> None:
    batch = unlearncanvas_generation_batch("Cubism")

    assert len(batch) == 40
    assert batch[0].filename(188) == "Cubism_Architectures_seed188.jpg"
    assert batch[-1].filename(188) == "Waterfalls_seed188.jpg"


def test_object_sweep_prompts_match_released_anchor_order() -> None:
    anchors = {name: [f"{name} anchor {index}." for index in range(79)] for name in UNLEARNCANVAS_OBJECTS}

    prompts = build_object_sweep_prompts(anchors)

    assert len(UNLEARNCANVAS_OBJECT_SWEEP_STYLES) == 49
    assert len(prompts) == 20 * 49
    assert prompts[0].prompt == "Architectures anchor 0 in Abstractionism style."
    assert prompts[38].prompt == "Architectures anchor 39 in Sketch style."
    assert prompts[48].style == "Watercolor"
    assert prompts[48].filename(42) == "Architectures_seed42_48.jpg"
    assert prompts[-1].filename(42) == "Waterfalls_seed42_979.jpg"


def test_anchor_normalization_strips_one_period() -> None:
    assert normalize_anchor_prompt("  A cat. ") == "A cat"
    assert normalize_anchor_prompt("A cat..") == "A cat."
