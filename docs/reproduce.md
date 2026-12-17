# Reproduction notes

[CPU tables and GPU runs](../scripts/README.md) · [Paper configs](../configs/paper/README.md) · [Illustrated edits](../paper/cases/README.md)

## Small end-to-end run

Use Linux, Python 3.12 and a BF16 CUDA GPU. A tested setup uses PyTorch 2.8.0
with torchvision 0.23.0 and CUDA 12.8. From the repository root, run
`python -m pip install -e '.[bench]'` and `bash scripts/quickstart.sh`. Pass a new output directory
as the first argument to repeat it. Downloads include SANA-Sprint, SigLIP 2 and
AlexNet. No D-Scope weights, private prompt corpus or SAM 3 access are needed.

The [script](../scripts/quickstart.sh) uses the 200 development captions in FSGS-Bench.
It reserves 16 for RMS calibration and 16 for the index. Of the remaining 168,
160 train the 2,304-feature SAE for 100 steps and eight are validation prompts.
It pools four positive images per eligible feature. The held-out blue-door edit
uses the bundled mask and seed 0, with a direction retrieved from the new index.

- `train/final_metrics.json` gives validation reconstruction and sparsity.
- `retrieval.json` and `steer/summary.json` should agree on the top feature.
- `steer/scores.json` reports regional SigLIP gain and LPIPS outside the mask.
  Zero strength is the control. Positive strength can help or hurt alignment.

To rescore a masked `dscope steer` run with a text query and a saved baseline,
run `python -m scripts.score_edit runs/quickstart/steer` from the same directory.

## Artifacts

Use `hf auth login` for the [checkpoints](codebooks.md). Full benchmark runs
require SAM 3 access. Dictionary evaluation uses gated DINOv3 weights and
a matching torchvision build. Fixed edit recipes include their masks.

## 1. SAE dictionaries

Run `bash scripts/dictionaries.sh plan` on CPU. For training, download the
[500,000 captions](../configs/paper/dictionaries/README.md) and choose a job.

```bash
job=sana_sprint_0.6b__layer_14
bash scripts/dictionaries.sh train "$job"
bash scripts/dictionaries.sh evaluate "$job"
```

## 2. Visual index

[Build a catalog](../configs/paper/visual_index/README.md) from 10,000 prompts.
The first 1,000 prompts and seeds match dictionary evaluation. Nitro caption
cleaning can differ between these runs, so images may differ.

## Retrieval and steering

The paper describes subtracting normalized embeddings. The [implementation](../src/dscope/retrieval/query.py)
subtracts raw SigLIP 2 embeddings and normalizes the difference.
Use `dscope steer --rho` for masked edits. The step size is ρ times the
[residual RMS](../configs/steering_eval/sana_student_rms.json) measured on 200 source prompts at seed 0.

## Scoring

Use the [single-SAE benchmark](../scripts/README.md#benchmark-one-sae) for all cases and three seeds.
The paper requires an active intervention
and a nonempty pixel mask. Scoring saved PNGs alone would admit 992 cases
instead of 984 for the SANA student at seed 0. Keep the [benchmark script’s](../scripts/benchmark.sh)
batch sizes and condition order to limit BF16 rounding differences.

Select the highest regional SigLIP gain per case and seed. Break ties by lower
LPIPS-out and then lower ρ. Average over cases valid for all five groups in a single-SAE run or all 33 in the paper run.

## Feature judging

Five judges each see 16 patches sampled from the top 64. At least nine must
show the change. The [request template](../configs/steering_eval/feature_judge.json)
includes the prompt, four examples and response format. Use a 4 × 4 JPEG card
at quality 92. The [recorded counts](../scripts/steering_eval/data/feature_judgments.parquet)
support offline analysis.

## Applications

- [Style suppression](../configs/paper/style_suppression/README.md#run-the-style-study) uses a separate object classifier.
- [Feature readout](../configs/paper/nudity_readout/README.md) uses the released activations and human labels. Raw images are optional and contain synthetic adult nudity.
