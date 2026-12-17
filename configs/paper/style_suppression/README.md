# Style suppression (App. F)

Single-feature style suppression with the 30 layer-14 SAE dictionaries
(Fig. 8a/c, App. F), following the activation-based feature selection of
SAeUron, and the generator-specific style classifiers that score it.

| File | Paper | Contents |
| --- | --- | --- |
| `common10.yaml` | Tabs. 12-14, Figs. 8a/c, 9-12 | The reported study: 10 target styles x 8 UnlearnCanvas objects x seeds 188/288/588/688/888; SANA-Sprint 2 steps at guidance 4.5, Nitro-1-PixArt 1 step at timestep 400 and guidance 0; one feature per style and SAE, scale by the negative target-style mean above the all-style mean, cyclic mismatched control; baseline gate 80% |
| `units.yaml` | Tab. 13 | The 30 SAEs (2 generators x 5 input settings x 3 families at layer 14) and the SHA-256 of each checkpoint |
| `screen_sana.yaml` | Tabs. 10-11, SANA-Sprint *External* | Baseline screen of all 50 styles x 8 objects x 3 seeds (1,224 images, 24 per classifier class) with the study's SANA-Sprint settings |
| `screen_nitro.yaml` | Tabs. 10-11, Nitro-1-PixArt *External* | The same screen for Nitro-1-PixArt |
| `classifier.yaml` | Tabs. 10-11 | Generator-specific 51-class datasets (50 styles plus `Seed_Images`, 20 objects x 20 official anchor prompts, prompts 1-18 train and 19-20 validation) and the ViT-L/16 classifier (Adam, learning rate 1e-5, weight decay 5e-4, cosine schedule, 10 epochs, batch 36, FP32, seed 304) |

The derived result tables behind Tabs. 10, 11, 13 and 14 are in
the `style_suppression_*` tables of [`paper/data/`](../../../paper/data/README.md);
`tests/repro/test_style_suppression_tables.py` recomputes the tables from them.

## Commands

The model-independent parts (`plan`, `aggregate`, `classifier plan`) run on
CPU; generation, classification and training need a GPU and the extra
`pip install 'd-scope[suppression]'` (`timm`, `torchvision`).

Style classifiers (App. F.1), per generator (`sana`, `nitro`):

```bash
C=configs/paper/style_suppression/classifier.yaml
dscope suppress classifier plan --config $C
dscope suppress classifier generate --config $C --output runs/style_classifier --model sana
dscope suppress classifier prepare --config $C --output runs/style_classifier --model sana
dscope suppress classifier train --config $C --output runs/style_classifier --model sana --wandb-mode disabled
```

`train` keeps the checkpoint with the best validation top-1 as
`classifiers/<model>/best.pt` and writes `validation_per_class.csv` (Tab. 11
*Val.*) and `metrics.json` (Tab. 10 *Validation*). W&B logging is offline by
default; `--wandb-mode disabled` runs without the `wandb` package.

External evaluator columns (Tabs. 10-11): generate each generator's screen,
score it with the released UnlearnCanvas classifiers (the *Released* column),
then with each generator-specific classifier (*Matched* and *Other*):

```bash
S=configs/paper/style_suppression/screen_sana.yaml
U=configs/paper/style_suppression/units.yaml
dscope suppress generate --stage baseline --config $S --units $U --checkpoints-root unused --output runs/screen_sana
dscope suppress evaluate --stage baseline --config $S --output runs/screen_sana \
  --style-classifier <released-style-classifier.pt> --object-classifier <released-object-classifier.pt>
dscope suppress classifier evaluate --config $C --model sana \
  --checkpoint runs/style_classifier/classifiers/sana/best.pt \
  --input-index runs/screen_sana/metrics/sana/baseline_predictions.csv --output runs/screen_sana/matched
```

The baseline stage reads no SAE checkpoint. `evaluate --stage baseline`
exits with status 2 when the baseline gate fails (expected for the released
classifier); its predictions are written either way.

## Run the style study

<details>
<summary>Using downloaded SAE checkpoints and pretrained classifiers</summary>

After `bash scripts/benchmark.sh all` the 30 layer-14 checkpoints are in the
downloader layout. The following commands link them into the style evaluator's
expected directory structure and fetch the two pretrained style classifiers.

```bash
export SAE_ROOT="$PWD/runs/style/checkpoints"
for family in sana nitro; do
    for dir in "$PWD/data/$family-layer14/sae/units/"*; do
        dest="$SAE_ROOT/$family/units/$(basename "$dir")/checkpoints"
        mkdir -p "$dest"
        ln -s "$dir/best.pt" "$dest/best.pt"
    done
done
hf download jiahaozhang2003/D-Scope-StyleClassifier-SANA-Sprint model.pt --local-dir runs/style/pretrained/sana
hf download jiahaozhang2003/D-Scope-StyleClassifier-Nitro-1-PixArt model.pt --local-dir runs/style/pretrained/nitro
```

When using pretrained classifiers, set `export STYLE_MODELS="$PWD/runs/style/pretrained"`.
Leave `STYLE_MODELS` unset when training the classifiers yourself. Set `OBJECT_CLASSIFIER`
to the path of the separately supplied UnlearnCanvas ViT-L/16 object classifier.
Run `bash scripts/applications.sh style` to generate and score the interventions.

</details>

For individual stages use the following commands.

```bash
P=configs/paper/style_suppression/common10.yaml
dscope suppress plan --config $P --units $U
dscope suppress generate --stage all --config $P --units $U \
  --checkpoints-root <sae-checkpoints> --output runs/style_suppression
dscope suppress evaluate --stage baseline --config $P --output runs/style_suppression \
  --style-classifier <style-classifier.pt> --object-classifier <released-object-classifier.pt> --model sana
dscope suppress evaluate --stage full --config $P --units $U --output runs/style_suppression \
  --style-classifier <style-classifier.pt> --object-classifier <released-object-classifier.pt> --model sana
dscope suppress aggregate --output runs/style_suppression/tables \
  --summary runs/style_suppression/metrics/summary.csv \
  --predictions runs/style_suppression/metrics/predictions.csv \
  --baseline-gate sana=runs/style_suppression/metrics/sana/baseline_gate.json \
  --baseline-gate nitro=<nitro run>/metrics/nitro/baseline_gate.json
```

`--checkpoints-root` must hold `<family>/units/<unit_id>/checkpoints/best.pt`
for every unit of `units.yaml`. The style classifier is the one trained for
the same generator; the object classifier is the released UnlearnCanvas
ViT-L/16 object classifier. `generate` and `evaluate` accept
`--model sana|nitro`, `--unit-ids` and `--target-styles` to shard the work;
shards keep the global mismatch order, and `aggregate` takes the
`summary.csv` / `predictions.csv` files of all shards. It writes
`per_style.csv` (Tab. 14), `per_sae.csv` (Fig. 9, with 95% intervals from
10,000 bootstrap resamples of the 50 style x seed clusters when predictions
are given), `configurations.csv` (Tab. 13, including the preservation-first
selection) and `metrics.json`.

## UnlearnCanvas anchor prompts

Feature selection and the classifier datasets use the official UnlearnCanvas
anchor prompts, one file per object, from the SAeUron repository
([cywinski/SAeUron](https://github.com/cywinski/SAeUron), Apache-2.0) at
commit `1a4302aa47f436fd2df68ece1d763248b83ece37`:
`UnlearnCanvas_resources/anchor_prompts/finetune_prompts/sd_prompt_<Object>.txt`.
They are not shipped with D-Scope. On first use they are downloaded from that
commit into the user cache (`$DSCOPE_CACHE_DIR`, else `$XDG_CACHE_HOME/dscope`,
else `~/.cache/dscope`) and every file is checked against the SHA-256 table in
`dscope.applications.suppression.resources`. Offline, point `--resource-root`
or `$DSCOPE_UNLEARNCANVAS_RESOURCES` at the `UnlearnCanvas_resources`
directory of a SAeUron checkout at that commit, or fetch the files beforehand
with `dscope suppress fetch-prompts`. The prompts originate from the
UnlearnCanvas benchmark (Zhang et al., 2024); cite SAeUron (Cywiński and Deja,
2025) and UnlearnCanvas when using them.
