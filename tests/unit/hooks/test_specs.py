from __future__ import annotations

from dscope.hooks import load_hook_specs


def test_load_hook_specs_from_yaml(tmp_path) -> None:
    path = tmp_path / "hooks.yaml"
    path.write_text(
        """
hooks:
  - name: block_0
    module_path: transformer.blocks.0
    activation_type: visual_resid_post
    io: output
""",
        encoding="utf-8",
    )

    specs = load_hook_specs(path)

    assert specs[0].name == "block_0"
    assert specs[0].module_path == "transformer.blocks.0"


def test_load_hook_specs_formats_layer_template(tmp_path) -> None:
    path = tmp_path / "hooks.yaml"
    path.write_text(
        """
hook_template:
  name: block_{layer:02d}_resid_post
  module_path: transformer_blocks.{layer}
  activation_type: visual_resid_post
  io: output
hooks:
  - name: block_00_resid_post
    module_path: transformer_blocks.0
    activation_type: visual_resid_post
    io: output
""",
        encoding="utf-8",
    )

    specs = load_hook_specs(path, layer=12)

    assert specs[0].name == "block_12_resid_post"
    assert specs[0].module_path == "transformer_blocks.12"


def test_load_block_update_hook_spec_from_template(tmp_path) -> None:
    path = tmp_path / "hooks.yaml"
    path.write_text(
        """
hook_template:
  name: block_{layer:02d}_update
  module_path: transformer_blocks.{layer}
  activation_type: visual_block_update
  io: output_minus_input
  input_index: 0
""",
        encoding="utf-8",
    )

    spec = load_hook_specs(path, layer=14)[0]

    assert spec.name == "block_14_update"
    assert spec.io == "output_minus_input"
    assert spec.input_index == 0
