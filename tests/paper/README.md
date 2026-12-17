# Paper figure and table tests

Check that `paper/` reproduces the paper's figures and tables. References in
`fixtures/reference/`:

| Fixture | Content |
| --- | --- |
| `tab*.tex`, `fig13b_pooling_sensitivity.tex` | One table each, verbatim from the paper's `main.tex` |
| `<figure>_marks.csv` | Plotted values of the figure PDFs (`panel,series,x,y,x2,y2`) |
| `fig4_data/*.csv`, `fig7_plot_points.csv` | Data tables behind Fig. 4 and Fig. 7 |
| `raster/*.png` | Figure PDFs rasterized with `pdftoppm -r 72 -gray` |

The marks come from `tools/extract_reference_marks.py` (PyMuPDF; calibrates
axes from ticks, labels marks by colour and shape). The tests do not run it:

```bash
pip install pymupdf
python tests/paper/tools/extract_reference_marks.py PATH/TO/paper-sources/figs
```

| Test module | Checks |
| --- | --- |
| `test_tables.py` | Every cell equals the paper (one documented rounding tie in Table 13); number counts; LaTeX modulo comments and whitespace |
| `test_figures.py` | `marks()` within 2e-4 of the panel span; Fig. 4 and Fig. 7 against their data tables; page sizes |
| `test_data.py` | `paper/data/` size limit, `SHA256SUMS` checksums, no identifying or label columns, only `paper/datasets.py` reads files |
| `test_render.py` | `python -m paper.render`: all items, single items, determinism, command line |
| `test_raster.py` | `slow`; renders within 3 grey levels mean absolute difference (needs `pdftoppm` and a Times-like font) |
