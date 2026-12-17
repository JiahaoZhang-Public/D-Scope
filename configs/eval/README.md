# Evaluation configs

| File | Command | Contents |
| --- | --- | --- |
| `semantic_coherence_top64.yaml` | `dscope evaluate coherence` | The frozen two-encoder semantic-coherence protocol for one SAE's evidence manifest: J = 64 unique images per feature, 4 x 4 token-cell patches on the 32 x 32 SANA-Sprint grid, DINOv3 ViT-L/16 and SigLIP 2 at pinned revisions, coverage over the whole 18,432-feature dictionary (`feature_count`) |

This is not the configuration behind the paper's dictionary tables. App. B.2
(Tabs. 4-5, Fig. 3) is `dscope evaluate dictionary` with
[`../paper/dictionaries/evaluation_sana.yaml`](../paper/dictionaries/evaluation_sana.yaml)
or `evaluation_nitro.yaml`: the same crop rule, J and encoders, applied to 184
features sampled per SAE (`semantic_feature_sample_count`, seed 0), with
coverage `|E| / 184` over the sampled features. That evaluation passes the
sampled feature IDs to the scorer and does not read `feature_count`.

For a Nitro-1-PixArt manifest, copy the file and set `crop.token_grid` to
`[64, 64]`; `dscope evaluate coherence` takes no command-line overrides.
