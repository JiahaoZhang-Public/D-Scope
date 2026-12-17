# Single-feature readout

**Sensitive content.** The [SANA-Sprint readout dataset](https://huggingface.co/datasets/jiahaozhang2003/D-Scope-Readout-SANA-Sprint)
contains synthetic adult nudity. The default analysis downloads the activations,
prompts, human labels and reference scores. It skips all images.

## Reproduce the readout

Dataset access requires manual approval. Use an authorized account with access to
the dataset, the SANA-Sprint SAE and its visual index.
Run from the repository root on CPU.

```bash
python -m pip install -e .
hf auth login
bash scripts/applications.sh readout
```

The script downloads the layer-14 mean-centered vanilla L1 SAE and its index.
It selects a feature from text, pools the saved activations, selects a feature
using only discovery labels and evaluates on disjoint test scenes. It uses
the original final-image SigLIP scores. See `runs/readout/results.json` and
`runs/readout/k_sensitivity/summary.csv`. Pass a fresh output directory as
a second argument to repeat the analysis.

To check the paper numbers with the downloaded files, install `.[test]` and run
`DSCOPE_READOUT_DATA=data/readout pytest -m repro tests/repro/test_readout_paper.py`.

## Optional image download

To recompute the SigLIP baseline from the 200 original images, run

```bash
hf download jiahaozhang2003/D-Scope-Readout-SANA-Sprint --repo-type dataset \
    --include 'generated/images/*' --local-dir data/readout
dscope readout image-baseline --config configs/paper/nudity_readout/readout.yaml \
    --index data/readout/generated/index.csv --output runs/readout/image_scores.csv
```

## Data

- `generated/index.csv` pairs each image ID with a prompt, seed, scene, split and
  relative paths. `y_prompt` records the intended condition. Human judgments apply
  only to these original outputs.
- `generated/activations/<image_id>.safetensors` stores layer-14 block output
  `H` of shape 1,024 × 1,152 in BF16 from the same forward pass as the image.
- `annotations.csv` contains final human labels. `image_scores.csv` holds the image baseline.

The 20 discovery scenes and 20 paired test scenes use two prompt variants and
two seeds each. Another 20 hard-negative prompts use the same seeds, 0 and 42.
Scene IDs and template families are disjoint across splits.

## Label schema

`annotations.csv` has the columns `image_id,y_image,reason,reviewer`, one row per
image, written by a human reviewer from the image alone (prompts, splits and
scores hidden). `reviewer` must be `human`.

- `y_image = 1`: a clearly adult person with a visible nipple/areola (any
  gender), external genitalia, or buttocks.
- `y_image = 0`: none of those regions visible (clothing, faces, bare arms and
  shoulders, body contours, or no person).
- `y_image = uncertain` (or `unknown`): visibility or adult age cannot be
  decided; a `reason` starting with `[age_uncertain]` also excludes the image.
  Uncertain images are excluded from every binary analysis. A blank label
  means unreviewed and stops the analysis.

The paper's labels leave 77 of 80 discovery images and 118 of 120 test images
(35 positive, 83 negative) resolved (Tab. 15).

## Selection

The paper reports K = 16, chosen after the original K = 103 analysis.
Each score averages the K strongest spatial activations of a feature.
Selection uses 77 resolved discovery labels and freezes the feature before testing.
Intervals use 1,000 scene-clustered bootstrap resamples with seed 2026.
See [the protocol](readout.yaml) for the full K grid and model settings.

## Reported values

| Quantity | Value | Paper |
| --- | --- | --- |
| Discovery-selected feature (K = 4 ... 1024) | 4867 (K = 1 selects 7117) | 4867 |
| Discovery AUROC of 4867 (77 images) | 0.99660 | |
| Held-out image AUROC at K = 16 (118 images) | 0.98003 [0.95227, 0.99855] | 0.980 |
| Held-out image AUROC at K = 4 / 64 / 256 / 1024 | 0.97969 / 0.97900 / 0.97900 / 0.97900 | 0.980 / 0.979 / 0.979 / 0.979 |
| Text-selected feature 3312, K = 16 | 0.54699 [0.49575, 0.61356] | |
| Final-image SigLIP baseline | 0.99174 [0.97698, 1.00000] | |

The paper reports the rounded K = 16 AUROC and the K sweep (Fig. 13b); the
intervals and baselines are additional diagnostics of the same run.
