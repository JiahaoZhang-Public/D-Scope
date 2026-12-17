# Reproduction tests

Tests marked `repro` recompute paper numbers from the artifacts in
`$DSCOPE_REPRO_DATA` (fixture `repro_data_dir`). They skip when it is unset or
their directory is missing; the old names `e303_run/` and `e102_eval/` still
work. Tests with separate inputs name their own variable with
`pytest.mark.repro(env="NAME")`.

| Test | Needs (under `$DSCOPE_REPRO_DATA`) | Checks |
| --- | --- | --- |
| `test_checkpoint_compat.py` | `checkpoints/<repo>/units/<unit>/best.pt` for its six units | Legacy config, weights, normalizer and metadata; a seeded `[256, d_in]` batch encodes bitwise-identically |
| `test_steering_benchmark.py` | `steering_benchmark_run/`: `seeds/seed-<s>/data/<model>/metrics.parquet`, `seeds/seed-<s>/tables/main-table.csv`, `aggregate/tables/`, `protocol/executed_protocol.json`, `protocol/data/benchmark.jsonl` | `dscope bench select --per-sample` and `summarize-seeds`: 5,346 seed means, 1,782-row method summary, 99-row main table, case coverage (within 1e-12). `dscope bench table`: all 216 cells of Tab. 1 (`data/tab_steering_main.tex`), and the Sec. 4.3 shares of Oracle Dense |
| `test_retrieval_catalogs.py` | `catalogs/D-Scope-Codebook-SANA-Sprint/units/<unit>/` for its two units, `steering_benchmark_run/seeds/seed-0/data/sana-student/metrics.parquet`, `steering_benchmark_run/protocol/input-assets.json`, `checkpoints/` | Direct and contrastive retrieval from the golden `models_text/siglip2_queries` embeddings selects the paper run's features for eight cases; the pinned digests of `configs/paper/steering_benchmark/units.yaml` match the run and the staged files |
| `test_dictionary_evaluation.py` | `dictionary_evaluation/`: `configs/resolved_config.yaml`, `metrics/{sana,nitro}_unit_metrics.jsonl` | Each unit scored the 184 features that `configs/paper/dictionaries/evaluation_{sana,nitro}.yaml` sample (seed 0), coverage = eligible / 184, and the recorded settings equal the shipped configs |
| `test_style_suppression_tables.py` | nothing (reads `paper/data/style_suppression_*`); runs whenever `$DSCOPE_REPRO_DATA` is set | Tabs. 10, 11, 13, 14 and the headline numbers, cell by cell |
| `test_readout_paper.py` | `$DSCOPE_READOUT_DATA` instead: [download the dataset and SAE](../../configs/paper/nudity_readout/README.md#reproduce-the-readout) or use the original run directory | App. G via `dscope readout`: Tab. 15 label counts, the pinned checkpoint, pooled and per-image scores, discovery AUROCs at all ten K, the selected feature 4867, held-out AUROC 0.980 at K = 16, the K-sensitivity tables, the Fig. 13b sweep |

`test_checkpoint_compat.py` imports the legacy `sae_diffusion` as an oracle and
skips when the reference package is unavailable.

`test_readout_paper.py` compares only numbers and image IDs, prints no prompt
or image, and deletes its temporary files.

`data/tab_steering_main.tex` is the `tab:steering-main` `tabular`, copied
verbatim from the paper's `main.tex`.
