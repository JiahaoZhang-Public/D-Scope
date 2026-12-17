# Paper figures and tables

[Browse the original case studies](cases/README.md) for paired visual examples, their exact settings and the qualitative limitations.

Renders the paper's quantitative figures (PDF) and tables (`.tex`) from the
derived tables in [`data/`](data/README.md). Not part of the `dscope` wheel.

## Render

```bash
pip install -e ".[paper]"                      # Matplotlib, pandas
python -m paper.render all --out build/paper   # every item
python -m paper.render fig3 tab1 --out build/paper
python -m paper.render --list                  # what each key renders
```

Outputs use the paper sources' paths, so they replace those files one to one:
`fig3_sae_training/training_recipe.pdf`,
`fig4_benchmarking/panels/{panel_b_target_gain,panel_c_centering,legend}.pdf`,
`app_sae_training/*.pdf`, `app_fig_benchmark/*.pdf`, `app_fig_style/*.pdf`,
`fig5_broader_uses/panel_a_style_suppression.pdf` and `tables/*.tex` (complete
`table` environments of `main.tex`). Rendering is deterministic and takes
seconds on a CPU. Without Times New Roman or Nimbus Roman, text falls back to
DejaVu Serif (widths change, plotted values do not).

## Map

| Key | Paper item | Module | Data |
| --- | --- | --- | --- |
| `fig3` | Fig. 3, dictionary quality (a-d) | `figures/dictionary_quality.py` | `dictionary_metrics.csv` |
| `fig4` | Fig. 4 (b), (c) and legend | `figures/steering.py` | `steering_per_seed_metrics.csv` |
| `fig5` | Fig. 5, sparsity and evidence | `figures/sparsity_evidence.py` | `dictionary_metrics.csv` |
| `fig6` | Fig. 6, quality across layers | `figures/depth_distributions.py` | `dictionary_metrics.csv` |
| `fig7` | Fig. 7, category and source context | `figures/category_context.py` | `steering_per_seed_metrics.csv` |
| `fig8` | Fig. 8 (a), style suppression | `figures/broader_uses.py` | `style_representatives.csv` |
| `fig9` | Fig. 9, style-suppression trade-offs | `figures/style_configurations.py` | `style_unit_metrics.csv` |
| `fig13` | Fig. 13 (b), pooling sensitivity | `tables/readout_tables.py` | `readout_aggregates.json` |
| `tab1` | Tab. 1, steering benchmark | `tables/steering_main.py` | `steering_per_seed_metrics.csv` |
| `tab4`, `tab5` | Tabs. 4-5, complete dictionary results | `tables/dictionary_results.py` | `dictionary_metrics.csv` |
| `tab7` | Tab. 7, visual index size | `tables/visual_index_size.py` | `visual_index_sizes.csv` |
| `tab10`, `tab11` | Tabs. 10-11, style evaluators and retained styles | `tables/style_tables.py` | `style_evaluator_*.csv`, `style_per_style_metrics.csv` |
| `tab13`, `tab14` | Tabs. 13-14, style-suppression results | `tables/style_tables.py` | `style_unit_metrics.csv`, `style_per_style_metrics.csv` |
| `tab15` | Tab. 15, readout annotation counts | `tables/readout_tables.py` | `readout_aggregates.json` |

`style.py` holds the style measured in the paper's PDFs, `datasets.py` the only
file readers, `marks.py` the plotted-value records the tests compare.
The [experiment list](../scripts/README.md) covers additional tables and the
input required for each comparison.

## What the renderer covers

The renderer reconstructs the quantitative panels from the included scores.
Figure 2 is a schematic. The [case gallery](cases/README.md) includes original image grids. Rebuilding
them from scratch requires new generations and, for some panels, feature cards. The
[readout guide](../configs/paper/nudity_readout/README.md) covers the separate dataset
and human labels.
Tables that only describe experimental settings are available in the paper.

## Known difference

Tab. 13, control UA of Nitro-1-PixArt, JumpReLU, LayerNorm: the data give
exactly 50.75% (203 of 400 target images), printed as 50.7 in the paper and
50.8 here.

## Tests

`tests/paper/` checks the rendered tables and plotted values against the
reference fixtures, as well as the packaged data and command line. `tests/paper/test_raster.py` (marker `slow`, needs `pdftoppm`)
compares rasterized renders with the paper's figures. Fixtures:
`tests/paper/README.md`.
