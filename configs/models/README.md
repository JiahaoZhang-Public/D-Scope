# Model configs

Default configurations for the diffusion-transformer adapters in
`dscope.models`. `type` names the registered adapter; the remaining keys are
passed to its `load`.

| File | Adapter | Checkpoint |
| --- | --- | --- |
| `sana_sprint.yaml` | `sana_sprint` | `Efficient-Large-Model/Sana_Sprint_0.6B_1024px_diffusers` |
| `nitro_1_pixart.yaml` | `nitro_pixart` | `amd/Nitro-1-PixArt` on the PixArt-Sigma XL 1024 base, both at pinned revisions |
