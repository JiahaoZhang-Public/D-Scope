# Steering benchmark (Sec. 4.3, Fig. 4, Tab. 1, App. D)

Configs of the fine-grained single-feature steering benchmark (FSGS-Bench,
data in [`benchmarks/fsgs/`](../../../benchmarks/fsgs/)). The paper run steers
layer 14 of three model environments (SANA-Sprint student, Nitro-1-PixArt
student, SANA-Sprint teacher) at generation seeds 0, 1 and 2 on all 1,000
cases, with 15 SAEs per generator family, direct and contrastive top-1
retrieval, and ten relative-L2 strengths `rho` for every SAE and for Oracle
Dense. Each case-seed keeps the strength with the largest Region SigLIP Delta
(ties: lower LPIPS-out, then lower `rho`); every method of a model and seed is
then averaged over the cases valid for all 33 methods, and Tab. 1 reports the
mean and sample SD of the three seed means (x 1,000).

| File | Contents |
| --- | --- |
| `run.yaml` | The paper run: environments, strengths, retrieval, evaluation and selection settings; the `--protocol` of every command below |
| `units.yaml` | The 30 layer-14 SAEs: released checkpoint and feature-index repositories, revisions and paths, and each file's SHA-256 |
| `evaluation.yaml` | Metric constants (`dilation_px` 12, `bbox_margin` 0.15, SAM 3 threshold) |
| `segmentation_aliases.yaml` | Ordered SAM 3 fallback prompts for empty region masks |
| `tables.yaml` | Layout of Tab. 1 (`dscope bench table`) |
| `protocol.yaml` | The benchmark protocol with the one-step generator environments; the `--protocol` of the Fig. 1 teaser run ([`../teaser/`](../teaser/)) |

Names: `prompt_rewrite` is the machine key of the **Oracle Prompt** baseline
(the benchmark target prompt with the same noise); `steering_vector`
conditions and the `dense` method group are the **Oracle Dense** baseline (the
source/target activation difference). Both keys are kept for compatibility
with the released records.

## Main steering table

Use `python -m paper.render tab1 --out build/paper` to render the table from the
included per-seed means. The following alternative needs nine additional
`metrics.parquet` files, one per model and seed, with 1,000 cases per condition.
For each
seed `S` and environment `ENV`:

```bash
dscope bench select --per-sample --split all \
    --results seeds/seed-$S/data/$MODEL/metrics.parquet --out selected/seed-$S/$ENV
```

(`$MODEL` is `sana-student`, `nitro-student` or `sana-teacher` for
`sana_student_default`, `nitro_student_default`, `sana_teacher_default`), then

```bash
dscope bench summarize-seeds --selected-root selected --out summary
dscope bench table --summary summary/method_summary.csv --out tab1.tex
```

`summary/per_seed_metrics.csv` holds the seed means behind Fig. 4 and
App. D (all difficulty and topic strata), `method_summary.csv` every mean,
SD and share of Oracle Dense (`region_delta_pct_of_dense`), and
`case_coverage.csv` the common valid population of each model and seed.
`tests/repro/test_steering_benchmark.py` checks all 5,346 seed means and all
216 cells of Tab. 1 against the paper.

## Run one SAE

Use [the single-SAE command](../../../scripts/README.md#benchmark-one-sae) to run all cases,
seeds and strengths for one dictionary with all three baselines. The summaries
use the intersection of valid cases across the five resulting groups.

## The full run

Per environment `ENV` and seed `S` (`C=configs/paper/steering_benchmark`):

```bash
# References (source and target images with shared noise) and SAM 3 masks.
dscope bench generate --protocol $C/run.yaml --environment $ENV --method references --seeds $S --run refs
dscope bench masks --run refs --seeds $S --seg-revision 3c879f39826c281e95690f02c7821c4de09afae7 \
    --prompt-aliases $C/segmentation_aliases.yaml --batch-size 4
# R(t): 200 development source prompts at seed 0 (once per environment).
dscope bench calibrate --protocol $C/run.yaml --environment $ENV --seeds 0 --output rms/$ENV.json
# Every SAE (repeat --unit/--sae/--feature-index), both retrieval strategies, Oracle Dense, anchors.
RHOS="0.05 0.1 0.15 0.2 0.3 0.4 0.5 0.75 1.0 1.5"
dscope bench generate --protocol $C/run.yaml --environment $ENV --method sae_single_feature \
    --units $C/units.yaml --unit <unit_id> --sae <best.pt> --feature-index <manifest.json> \
    --retrieval-strategy contrastive --residual-rms rms/$ENV.json --rhos $RHOS --seeds $S \
    --references-run refs --run run --score --no-images --score-buffer-size 1000 --lpips-batch-size 32
dscope bench generate --protocol $C/run.yaml --environment $ENV --method steering_vector \
    --residual-rms rms/$ENV.json --rhos $RHOS --seeds $S --references-run refs --run run --score --no-images \
    --score-buffer-size 1000 --lpips-batch-size 32
dscope bench generate --protocol $C/run.yaml --environment $ENV --method anchors \
    --seeds $S --references-run refs --run run --score --score-buffer-size 1000 --lpips-batch-size 32
dscope bench select --per-sample --split all --results run/metrics --out selected/seed-$S/$ENV
```

`--score` scores every generated image in memory, as the paper run did, and
writes `run/metrics/<condition>.jsonl`; a row is valid only when its
intervention was active (at least two source-mask tokens; for Oracle Dense also
a target mask and a non-zero direction) and its source mask is non-empty.
Without `--score`, the images are written as PNGs and can be scored with
`dscope bench evaluate --lightweight --split all --config $C/evaluation.yaml`,
whose rows count as valid whenever the source mask is non-empty (see
`dscope.bench.evaluate`).

Checkpoints: `units/<unit_id>/best.pt` of `jiahaozhang2003/D-Scope-SAE-SANA-Sprint`
and `jiahaozhang2003/D-Scope-SAE-Nitro-1-PixArt`; feature indexes:
`units/<unit_id>/manifest.json` and `index.safetensors` of
`jiahaozhang2003/D-Scope-Codebook-SANA-Sprint` and
`jiahaozhang2003/D-Scope-Codebook-Nitro-1-PixArt`, at the revisions of
`units.yaml` (the SANA teacher uses the SANA-Sprint units).
