from __future__ import annotations

import pytest

from dscope.hooks import transformer_block_hook_spec
from dscope.models import NitroPixArtAdapter, SanaSprintAdapter


@pytest.mark.parametrize("adapter", [SanaSprintAdapter(), NitroPixArtAdapter()])
def test_visual_adapters_resolve_output_and_update_hooks(adapter) -> None:
    output = adapter.resolve_visual_hook(14, "block_output")
    update = adapter.resolve_visual_hook(14, "block_update")

    assert output.name == "block_14_resid_post"
    assert output.module_path == "transformer_blocks.14"
    assert output.io == "output"
    assert update.name == "block_14_update"
    assert update.module_path == "transformer_blocks.14"
    assert update.io == "output_minus_input"
    assert update.input_index == 0


def test_visual_hook_rejects_unknown_mode() -> None:
    with pytest.raises(ValueError, match="unsupported visual hook mode"):
        transformer_block_hook_spec(layer=2, hook_mode="attention")
