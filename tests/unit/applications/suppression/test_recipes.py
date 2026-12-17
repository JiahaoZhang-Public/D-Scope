"""The two style recipes use the paper's paired controls and trained evaluators."""

from pathlib import Path

import pytest
from scripts.suppress import CLASSIFIERS, CONDITIONS, ROOT, check_triplet

from dscope.applications.suppression import load_config, runner


@pytest.mark.parametrize("name", ["mosaic-cats", "pencil-cats"])
def test_recipe_matches_paper_inputs(name: str) -> None:
    recipe = ROOT / f"examples/style/{name}.yaml"
    example = load_config(recipe)
    directory = ROOT / "configs/paper/style_suppression"
    protocol = load_config(directory / "common10.yaml")
    family, style = example["model"], example["style"]
    assert family in CLASSIFIERS
    assert runner.Unit(family, example["unit"]) in runner.load_units(directory / "units.yaml")
    control = runner.mismatched_style(style, runner.target_styles(protocol, family))
    assert set(example["rules"]) == {style, control}
    assert example["seed"] in protocol["task"]["evaluation_seeds"]
    assert example["object"] in protocol["task"]["objects"]
    prefix = recipe.parent / example["paper_prefix"]
    for condition in CONDITIONS:
        assert Path(f"{prefix}-{condition}.jpg").is_file()


def test_suppression_requires_recognition_and_specificity() -> None:
    assert check_triplet(["Mosaic", "Dapple", "Mosaic"], "Mosaic")
    assert not check_triplet(["Dapple", "Dapple", "Mosaic"], "Mosaic")
    assert not check_triplet(["Mosaic", "Mosaic", "Mosaic"], "Mosaic")
    assert not check_triplet(["Mosaic", "Dapple", "Dapple"], "Mosaic")
