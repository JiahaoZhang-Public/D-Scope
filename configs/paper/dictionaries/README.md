# SAE dictionaries (App. B)

Configs for the 150 sparse autoencoders of the paper: 2 generators (SANA-Sprint
0.6B, Nitro-1-PixArt 0.6B) x 5 layers (2, 8, 14, 20, 26) x 5 input settings x
3 SAE families (L1, TopK, JumpReLU), trained on post-block residual
activations (App. B.1, Tab. 3) and evaluated in App. B.2.

| File | Paper | Contents |
| --- | --- | --- |
| `protocol.yaml` | Tab. 3 | Experimental grid, generators and one-step generation settings, prompt corpus and 475k / 12.5k / 12.5k split, coefficient grid of the sparsity search, formal training settings, and the four shared-forward `training_jobs` |
| `units.yaml` | Tab. 3 "Sparsity tuning" | Final sparsity settings of all 150 units: the selected L1 coefficient, or JumpReLU coefficient and initial-L0 target, with the validation mean L0 and MSE of the selected 20k-update trial; TopK units are fixed at k = 64 |
| `sparsity_search/layer_14.yaml` | Tab. 3 "Sparsity tuning" | Design of the layer-14 adaptive search rounds |
| `sparsity_search/remaining_layers.yaml` | Tab. 3 "Sparsity tuning" | Design of the adaptive search for layers 2, 8, 20, 26 |
| `evaluation_sana.yaml`, `evaluation_nitro.yaml` | App. B.2 | Dictionary evaluation of the 75 units of each generator: 1,000 held-out prompts, reconstruction, sparsity, utilization, and DINOv3 / SigLIP 2 coherence on 184 sampled features per SAE |

## Reproduce the training configs

```bash
hf download jiahaozhang2003/D-Scope-TrainingPrompts-ReLAION-COCO \
    data/laion_coco_prompts_500k.jsonl --repo-type dataset --local-dir .
dscope train expand-units \
    --protocol configs/paper/dictionaries/protocol.yaml \
    --out runs/dictionaries/configs
dscope train multi --config runs/dictionaries/configs/sana_sprint_0.6b__layer_14.yaml
```

`expand-units` writes one `dscope train multi` config per training job
(`<model>__layer_14.yaml`, `<model>__layers_02_08_20_26.yaml`) and a
`manifest.json` with the 150 unit IDs. The jobs reproduce the four jobs that
trained the released checkpoints: the same units in the same order, the same
activation pipeline, validation and logging settings, and the same generation
settings. The prompt file must be the 500k-row ReLAION-COCO materialization
whose SHA-256 is `prompt_dataset.materialized_sha256`, released as
`data/laion_coco_prompts_500k.jsonl` of the dataset repository
`jiahaozhang2003/D-Scope-TrainingPrompts-ReLAION-COCO` (`prompt_dataset.release`);
`training_jobs.prompt_path` is that path relative to the working directory,
and `--prompt-path` points the jobs elsewhere. `configs/data/laion_coco_prompts.yaml`
(a two-way split) is not this corpus. W&B logging is off; set
`--wandb.enabled true` (and an entity) on `dscope train multi` to enable it.

Unit IDs have the form `<model>__layer_<NN>__<input setting>__<family>`, for
example `sana_sprint_0.6b__layer_14__mean_center_mean__vanilla_l1`, and are
the unit names of the released checkpoint repositories
(`jiahaozhang2003/D-Scope-SAE-SANA-Sprint`, `jiahaozhang2003/D-Scope-SAE-Nitro-1-PixArt`).

## Matched-sparsity search

For every generator, layer and input setting, each L1 and JumpReLU unit uses
the setting with the lowest held-out validation MSE among 20k-update trials
whose validation mean L0 lies in [64, 100]. The selections came from three
stages (`dscope.train.sparsity_search`):

1. a five-point coefficient grid on all layers (`protocol.yaml`
   `parameter_tuning`; JumpReLU trials at initial L0 = 100);
2. adaptive rounds at layer 14 that interpolate the monotone log-log response
   of L0 to the searched value (`sparsity_search/layer_14.yaml`);
3. adaptive rounds at layers 2, 8, 20 and 26 that reuse the layer-14 JumpReLU
   response (`sparsity_search/remaining_layers.yaml`).

`units.yaml` freezes the outcome, including the ID of each selected trial
(`__coef_NN` for grid trials, `__autotune_rN_NN` and `__remaining_rN_NN` for
adaptive rounds). The search's decision steps are available as
`dscope train sparsity-search grid | grid-select | trials | select | propose`;
running the trials themselves is `dscope train multi` on the proposed units.
