"""Programmatic visual-transformer hook requests."""

from __future__ import annotations

from dscope.hooks.specs import HookSpec


def transformer_block_hook_spec(*, layer: int, hook_mode: str, module_prefix: str = "transformer_blocks") -> HookSpec:
    """Build a block output or residual-update hook for a visual transformer."""
    if layer < 0:
        raise ValueError("hook layer must be non-negative")
    module_path = f"{module_prefix}.{layer}"
    if hook_mode == "block_output":
        return HookSpec(
            name=f"block_{layer:02d}_resid_post",
            module_path=module_path,
            activation_type="visual_resid_post",
            io="output",
        )
    if hook_mode == "block_update":
        return HookSpec(
            name=f"block_{layer:02d}_update",
            module_path=module_path,
            activation_type="visual_block_update",
            io="output_minus_input",
            input_index=0,
        )
    raise ValueError(f"unsupported visual hook mode: {hook_mode}")
