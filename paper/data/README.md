# Paper data

The renderer reads aggregate tables through `paper/datasets.py`. Additional
per-case scores are in [the analysis data](../../scripts/steering_eval/data/).

## Files

| File | Rows | Used by |
| --- | ---: | --- |
| `steering_per_seed_metrics.csv` | 5,346 | Tab. 1, Fig. 4 (b, c), Fig. 7 |
| `dictionary_metrics.csv` | 150 | Fig. 3, Fig. 5, Fig. 6, Tabs. 4-5 |
| `visual_index_sizes.csv` | 30 | Tab. 7 |
| `style_unit_metrics.csv` | 30 | Fig. 9, Tab. 13 |
| `style_per_style_metrics.csv` | 300 | Tabs. 11, 13, 14 |
| `style_representatives.csv` | 4 | Fig. 8 (a) |
| `style_evaluator_summary.csv` | 2 | Tab. 10 |
| `style_evaluator_per_class.csv` | 102 | Tab. 11 |
| `readout_aggregates.json` | - | Tab. 15, Fig. 13 (b) |
| `style_suppression_summary.csv` | 600 | App. F repro (Tabs. 13, 14) |
| `style_suppression_baseline_gate_sana.json` | - | App. F repro (Tab. 11 Base.) |
| `style_suppression_baseline_gate_nitro.json` | - | App. F repro (Tab. 11 Base.) |
| `style_suppression_intervals.csv` | 30 | App. F repro (Fig. 9 intervals) |
| `style_suppression_evaluator_classes.csv` | 102 | App. F repro (Tab. 11 Val., Ext.) |
| `style_suppression_evaluator_summary.csv` | 2 | App. F repro (Tab. 10) |

## Contents and regeneration

### `steering_per_seed_metrics.csv`

Layer-14 steering results cover 3 generators (SANA-Sprint, Nitro-1-PixArt, SANA
teacher) x 33 methods (15 dictionaries x {direct, contrastive}, No
intervention, Oracle Prompt `prompt_rewrite`, Oracle Dense `dense`) x 18
strata (difficulty x topic, with `all`) x seeds 0-2. Each row is the mean over
common-valid cases after per-case best-of-sweep strength selection.
`region_delta` is Region SigLIP delta and `lpips_out` LPIPS-out, both
unscaled. Tab. 1 uses `all`/`all`; Fig. 7 the category x context strata.

Run [the benchmark script](../../scripts/benchmark.sh) to use
`dscope bench generate --score` for each environment and seed, followed by
`select` and `summarize-seeds`. Separate PNG evaluation has different mask
[eligibility rules](../../docs/reproduce.md#scoring).

### `dictionary_metrics.csv`

The 150-dictionary evaluation (validation-selected checkpoints):
2 generators x 5 layers x 3 families x 5 input settings. Plotted columns:
`eval_ev_model` and `eval_ev_raw` (EV in SAE input and raw space; raw empty for
LayerNorm), `eval_l0`, `train_active_fraction` (utilization over the
256,000-token inactivity window), `evidence_coverage` (share of 184 sampled
features with 64 positive distinct-image patches), `dino_mean`, `siglip_mean`
(empty when no sampled feature is eligible).

Use `dscope evaluate dictionary` per training job. Each dictionary is
evaluated on 1,000 held-out prompts from its generator.

### `visual_index_sizes.csv`

`features_with_evidence` and `indexed_features` (`eligible_top64_count`: all 64
evidence activations positive) from each `catalog.json` of the 30 layer-14
dictionaries, with the 1,000-image evidence coverage of
`dictionary_metrics.csv` for comparison.

Run `dscope evidence cache`, then `collect` and `finalize` for the 10,000
prompts. The resulting catalog includes the index. To build only the index
from the same cache, use `dscope index build`.

### `style_unit_metrics.csv`, `style_per_style_metrics.csv`, `style_representatives.csv`

Common-10 style suppression of the 30
layer-14 dictionaries: UA, IRA, CRA and 95% bootstrap intervals per
dictionary; UA, IRA, CRA, mismatched-feature UA and baseline recognition per
dictionary and style; the preservation-qualified representatives. Unchanged,
except two run-directory columns dropped from the per-style table.

Regenerate: `dscope suppress plan`, `generate` and `evaluate` per dictionary.

### `style_evaluator_summary.csv`, `style_evaluator_per_class.csv`

Accuracy columns only: overall and per-class accuracy of the
generator-specific style evaluators on their validation split (2,040
images per generator) and the external screen (1,224 images); the summary adds
the released UnlearnCanvas classifier and the other generator's evaluator on
the screen.

Regenerate: `dscope suppress classifier prepare`, `train` and `evaluate`.

### `readout_aggregates.json`

Nudity-readout aggregates as printed in the paper: annotation counts per
split and, per pooling size K, the selected feature and its held-out AUROC
(three decimals). The [readout guide](../../configs/paper/nudity_readout/README.md)
explains how to download the per-image activations and human labels and
recompute these results with `bash scripts/applications.sh readout`.

### `style_suppression_*`

Inputs of `dscope suppress aggregate` and of
`tests/repro/test_style_suppression_tables.py`, which recomputes Tabs. 10, 11,
13 and 14:

```bash
D=paper/data
dscope suppress aggregate --summary $D/style_suppression_summary.csv \
  --baseline-gate sana=$D/style_suppression_baseline_gate_sana.json --baseline-gate nitro=$D/style_suppression_baseline_gate_nitro.json \
  --output runs/style_suppression/tables
```

- `style_suppression_summary.csv`: UA, IRA, CRA and target-probability drop
  per SAE (30), style (10) and condition (targeted, mismatched), in the
  `dscope suppress evaluate --stage full` format. Reconstructed from the
  per-style table behind the paper's tables, which keeps 16 significant
  digits, so a few values differ from the original output in the last digit.
  Mismatched rows reuse the targeted example counts (40 / 360 / 40 by
  protocol).
- `style_suppression_baseline_gate_{sana,nitro}.json`: baseline style
  recognition and plain-object accuracy (`dscope suppress evaluate --stage
  baseline` on `common10.yaml`).
- `style_suppression_intervals.csv`: recorded 95% bootstrap intervals of
  targeted UA, IRA, CRA per SAE. `dscope suppress aggregate --predictions`
  recomputes them from the 264,000 per-image predictions (not included).
- `style_suppression_evaluator_classes.csv`: per generator and class, the
  matched classifier's validation and external accuracy
  (`validation_per_class.csv`, `per_class.csv`) and the released UnlearnCanvas
  classifier's accuracy from its screen predictions (24 images per class;
  plain images count as `Seed_Images`). Classes are balanced (40 validation
  images each), so column means equal top-1 accuracy.
- `style_suppression_evaluator_summary.csv`: per generator, best epoch,
  validation and external top-1 / top-5 of the matched classifier, and
  external top-1 of the released and the other generator's classifier.
