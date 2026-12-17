# Reproduce the paper

[Run one illustrated edit](../paper/cases/README.md) · [Train the SAEs](../docs/reproduce.md#1-sae-dictionaries) · [Benchmark one SAE](#benchmark-one-sae) · [All models](#gpu-experiments)

## Recompute results on CPU

Run from the repository root. The included scores require no model downloads.

```bash
python -m pip install -e '.[bench,paper]'
python -m scripts.analysis
python -m paper.render all --out build/paper
```

The [renderer](../paper/README.md) rebuilds the main figures and tables.
The analysis writes 20 CSVs under `build/analysis/`.

| Experiment | Output names |
| --- | --- |
| SAE depth and teacher timing | `nitro_depth`, `temporal` |
| Retrieval, random and mismatched controls | `retrieval`, `random_features` |
| Strength and evaluator comparisons | `strength`, `calibration`, `scorers` |
| Changes outside the mask | `mask`, `preservation`, `locality` |
| Patch and index ablations | `evidence_count`, `pooling`, `crop`, `sampling` |
| Attribute Control and masked FluxSpace | `control`, `fluxspace` |
| [Judges](../docs/reproduce.md#feature-judging) | `feature_judgments`, `edit_judgments` |
| [Two-feature edits](../paper/cases/README.md) | `illustrated_edits`, `multi_edit` |

### Reading the numbers

- `illustrated_edits` reports the six fixed recipes. `multi_edit` reports the
  threshold rule across 19 scenes and three seeds. The authors chose the
  illustrated strengths visually. They differ from the rule in four scenes.
- Average matched cases per seed, then take the mean and sample SD over seeds 0–2.
  Compute paired differences before rounding. Scale raw values by 1,000 only
  where indicated. PSNR is in dB.
- Calibration uses CLIP-L on separate concepts. Direct and contrastive TopK
  both select ρ = 0.30. The 495 test cases are valid across five dictionaries.
- Random controls use 198 complete cases from the 200-case retrieval panel.
  Feature judgments use 900 held-out cases and report SD across five judges.
- Fixed ρ and matched FluxSpace use recorded seed curves. FluxSpace interpolates
  at mean LPIPS-out 0.15. See [inputs and protocol notes](../docs/reproduce.md).

## Benchmark one SAE

Use a BF16-capable CUDA GPU with matching PyTorch and torchvision. Sign in with
access to [SAM 3](https://huggingface.co/facebook/sam3) and the [SAE and visual index](../docs/codebooks.md).

```bash
python -m pip install -e '.[bench,sam3]'
hf auth login
bash scripts/benchmark.sh single
```

The default is the layer-14 mean-centered TopK SAE on SANA-Sprint.
To change it, pass a [layer-14 unit ID](../configs/paper/steering_benchmark/units.yaml)
as the second argument. The matching student runs by default. For a SANA unit,
pass `sana_teacher_default` as the third argument to use the teacher.

The script downloads one SAE and its index, calibrates the residual RMS,
generates paired references, segments them and scores all 1,000 cases at
seeds 0, 1 and 2. Direct retrieval, contrastive retrieval and Oracle Dense each
use ten strengths. Oracle Prompt and no intervention complete the 96,000 scored rows.

Under `runs/benchmark-single/<unit>/<environment>/summary/`, check
`case_coverage.csv`, `per_seed_metrics.csv` and `method_summary.csv`.
The five groups share a common valid set per seed. It may differ from the
33-group set used in the paper. Intervention images are scored in memory.

## GPU experiments

Install `.[bench,paper,sam3,evaluation]` and sign in with access to the
[required models](../docs/reproduce.md#artifacts). Use `bash scripts/benchmark.sh all`
for the three generators, three seeds and 33 methods. The main table is
`runs/summary/main.tex`. For just the studies below, run `bash scripts/benchmark.sh inputs`
once to prepare the SANA student inputs.

<details>
<summary>Calibration and feature-rank sweeps</summary>

```bash
for mode in sweep rank; do
    for stage in prepare work merge; do
        python -m scripts.steering_eval.sweep_score --mode "$mode" --stage "$stage" --root runs/sweeps
    done
done
python -m scripts.analysis --sweep runs/sweeps/results/sweep.parquet \
    --rank runs/sweeps/results/rank.parquet --out build/new-sweeps
```

`prepare` needs no GPU. It plans 336,000 rows for calibration–test and
150,000 for the random and last-ranked features. The sweeps use the feature IDs in `scripts/steering_eval/data/`.
To check the ranking independently, write a separate file and compare it
with the shipped `rank_features.csv`. This leaves the sweep inputs unchanged.

```bash
unit=sana_sprint_0.6b__layer_14__mean_center_mean__topk
python -m scripts.steering_eval.derive_rank_features \
    --index "data/sana-layer14/indexes/units/$unit/manifest.json" --output runs/rank_features.csv
```

For a smoke run use a separate root
and pass `--seeds 0 --limit-cases 2` to all three stages. The paper analysis
requires the complete three-seed sweeps.

</details>

<details>
<summary>Regenerate and score the four edit studies</summary>

```bash
for experiment in independent visual retrieval temporal; do
    python -m scripts.steering_eval.replay "$experiment"
done
python -m scripts.analysis --replay runs/replay --out build/new-edits
```

Append `--plan` to a replay command to inspect its input batches on CPU.
The four runs keep the paper's feature IDs, signs and strengths, including
the choices made from descriptions, paired activations and different patch
indexes. They regenerate pixels and compute scores. They reuse the original
feature selections and judge responses. `visual` also runs Grounded SAM 2.1.
`temporal` needs the training prompt file for the teacher's separate RMS calibration.
Replay writes full-resolution PNGs. Use a fresh output root when changing inputs.
The analysis command replaces only the four replayed inputs.

</details>

<details>
<summary>Training-free baselines</summary>

```bash
for stage in prepare generate merge select regenerate; do
    python -m scripts.steering_eval.baselines --root runs/baselines --stage "$stage"
done
```

The default methods are D-Scope, masked FluxSpace and the two Attribute Control
schedules. The script writes per-strength metrics, selected strengths and
CLIP-H and DFN scores for selected edits. The CPU tables use the recorded
common cohort and curves.

</details>

### Multi-edit and intent parsing

Use the [fixed recipes](../paper/cases/README.md) for the illustrations.
Run the full sweep only for the 19-scene evaluation. The local parser is
independent of generation. Its six requests are in [queries.csv](../configs/steering_eval/queries.csv).

```bash
python -m scripts.steering_eval.multi_edit --out runs/multi
python -m scripts.steering_eval.intent_parser --cases configs/steering_eval/cases.csv \
    --queries configs/steering_eval/queries.csv --out runs/commands --models local:Qwen/Qwen3.5-0.8B --example
```

Use `--example` for the single worked example in the paper. The hosted
parser option sends prompts to OpenRouter and may incur charges.

## Applications

[Style suppression](../docs/reproduce.md#applications) requires the style and object classifiers.
Run `bash scripts/applications.sh readout` for the [feature readout](../configs/paper/nudity_readout/README.md)
with saved activations and human labels. This skips the optional sensitive images.
