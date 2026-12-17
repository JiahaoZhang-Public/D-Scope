"""Released legacy SAE checkpoints load in ``dscope`` and encode exactly as in the legacy implementation.

Reads ``$DSCOPE_REPRO_DATA/checkpoints/<repo>/units/<unit>/best.pt``: one
checkpoint per SAE family for each model, covering the ``none``, ``rms`` and
``mean_center`` (mean and geometric median) input transforms.

The legacy package ``sae_diffusion`` is imported only
inside this test, as a comparison oracle; ``src/dscope`` must never import it
(``tests/test_repository_boundary.py``). The test is skipped when the legacy
package is not installed.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pytest
import torch

from dscope.sae.checkpoint import load_checkpoint
from dscope.sae.normalize import uses_raw_activation_space

pytestmark = pytest.mark.repro

UNITS = (
    ("D-Scope-SAE-SANA-Sprint", "sana_sprint_0.6b__layer_14__mean_center_mean__vanilla_l1"),
    ("D-Scope-SAE-SANA-Sprint", "sana_sprint_0.6b__layer_14__mean_center_geometric_median__jumprelu"),
    ("D-Scope-SAE-SANA-Sprint", "sana_sprint_0.6b__layer_14__none__topk"),
    ("D-Scope-SAE-Nitro-1-PixArt", "nitro_1_pixart_0.6b__layer_14__rms__vanilla_l1"),
    ("D-Scope-SAE-Nitro-1-PixArt", "nitro_1_pixart_0.6b__layer_14__none__topk"),
    ("D-Scope-SAE-Nitro-1-PixArt", "nitro_1_pixart_0.6b__layer_14__mean_center_mean__jumprelu"),
)
OUTPUT_FIELDS = ("x_hat", "preacts", "acts", "active_feature_indices", "auxk_loss", "sparsity_loss")
BATCH_TOKENS = 256
SEED = 0


@torch.no_grad()
def _encode(bundle: Any, x: torch.Tensor, *, raw_space: bool) -> Any:
    """Run the SAE on ``x`` in the space it was trained in, as the trainer does."""
    x_model = x if raw_space else bundle.normalizer.transform(x)
    return bundle.sae(x_model)


def _assert_tree_equal(ours: Any, theirs: Any, path: str) -> None:
    if isinstance(theirs, torch.Tensor):
        assert isinstance(ours, torch.Tensor), path
        assert ours.dtype == theirs.dtype, path
        assert torch.equal(ours, theirs), path
    elif isinstance(theirs, dict):
        assert isinstance(ours, dict), path
        assert ours.keys() == theirs.keys(), path
        for key in theirs:
            _assert_tree_equal(ours[key], theirs[key], f"{path}.{key}")
    elif isinstance(theirs, list | tuple):
        assert type(ours) is type(theirs), path
        assert len(ours) == len(theirs), path
        for index, (ours_item, theirs_item) in enumerate(zip(ours, theirs, strict=True)):
            _assert_tree_equal(ours_item, theirs_item, f"{path}[{index}]")
    elif isinstance(theirs, float) and math.isnan(theirs):
        assert isinstance(ours, float), path
        assert math.isnan(ours), path
    else:
        assert type(ours) is type(theirs), path
        assert ours == theirs, path


@pytest.mark.parametrize(("repo", "unit"), UNITS, ids=[unit for _, unit in UNITS])
def test_legacy_checkpoint_loads_and_encodes_identically(repro_data_dir: Path, repo: str, unit: str) -> None:
    legacy_checkpoint = pytest.importorskip("sae_diffusion.sae.checkpoint")
    legacy_normalize = pytest.importorskip("sae_diffusion.sae.normalize")
    path = repro_data_dir / "checkpoints" / repo / "units" / unit / "best.pt"
    if not path.is_file():
        pytest.fail(f"missing checkpoint: {path}")

    ours = load_checkpoint(path)
    theirs = legacy_checkpoint.load_checkpoint(path)

    assert type(ours.sae).__name__ == type(theirs.sae).__name__
    assert ours.sae.config.as_dict() == theirs.sae.config.as_dict()
    _assert_tree_equal(ours.sae.state_dict(), theirs.sae.state_dict(), "sae_state_dict")
    _assert_tree_equal(ours.normalizer.state_dict(), theirs.normalizer.state_dict(), "normalizer")
    _assert_tree_equal(ours.metadata, theirs.metadata, "metadata")
    _assert_tree_equal(ours.trainer_state, theirs.trainer_state, "trainer_state")
    assert ours.optimizer_state == theirs.optimizer_state
    assert ours.metadata["unit_id"] == unit

    normalization_type = ours.normalizer.config.type
    raw_space = uses_raw_activation_space(normalization_type)
    assert raw_space == legacy_normalize.uses_raw_activation_space(normalization_type)
    generator = torch.Generator().manual_seed(SEED)
    x = torch.randn(BATCH_TOKENS, ours.sae.config.input_dim, generator=generator)

    ours_output = _encode(ours, x, raw_space=raw_space)
    theirs_output = _encode(theirs, x, raw_space=raw_space)

    for field in OUTPUT_FIELDS:
        _assert_tree_equal(getattr(ours_output, field), getattr(theirs_output, field), field)
    assert int((ours_output.acts > 0).sum()) > 0
