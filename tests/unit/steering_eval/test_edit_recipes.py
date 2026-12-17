"""The illustrated edits run without feature retrieval or a strength sweep."""

from pathlib import Path

import pytest
import torch
import yaml
from scripts.edit import edit_batch
from scripts.steering_eval.common import SOURCE

RECIPES = SOURCE / "examples/edits"


@pytest.mark.parametrize("path", sorted(RECIPES.glob("*.yaml")), ids=lambda path: path.stem)
def test_recipe_uses_fixed_masks_and_strengths(path: Path) -> None:
    recipe = yaml.safe_load(path.read_text())
    edits = recipe["edits"]
    directions = torch.arange(18432).reshape(-1, 1)
    names, hooks = edit_batch(edits, path.parent, directions)
    assert names == (["source", "edited"] if len(edits) == 1 else ["source", "first", "second", "both"])
    for i, (edit, (direction, mask, rho)) in enumerate(zip(edits, hooks, strict=True)):
        assert direction[:, 0].tolist() == [edit["feature"]] * len(names)
        assert 2 <= mask[0].sum() < 1024
        assert torch.equal(mask[0], mask[-1])
        assert rho[0] == 0
        assert rho[i + 1].item() == pytest.approx(edit["rho"])
        assert rho[-1].item() == pytest.approx(edit["rho"])
    if len(edits) == 2:
        assert hooks[0][2][2] == hooks[1][2][1] == 0
        same_mask = torch.equal(hooks[0][1], hooks[1][1])
        assert same_mask == (edits[0]["region"] == edits[1]["region"])
