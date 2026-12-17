# Hook configs

Default activation hook points for `dscope.hooks.load_hook_specs`. Each file
has a `hook_template` formatted with the requested `layer` and a default
`hooks` list (block 0).

| File | Activation |
| --- | --- |
| `sana_visual_resid_all.yaml`, `pixart_visual_resid_all.yaml` | Transformer block output (`visual_resid_post`) |
| `sana_visual_block_update_all.yaml`, `pixart_visual_block_update_all.yaml` | Block output minus block input (`visual_block_update`) |
