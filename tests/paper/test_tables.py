"""Every rendered table equals the corresponding table of the paper.

The paper's tables are verbatim excerpts of the paper's ``main.tex``
(``tests/paper/fixtures/reference/*.tex``). A rendered table must match its
excerpt cell by cell, and as LaTeX once comments and whitespace are removed.
The single known difference is listed in ``KNOWN_DIFFERENCES``.
"""

from __future__ import annotations

import statistics
from collections.abc import Callable
from fractions import Fraction
from pathlib import Path

import pytest
from paper.datasets import style_targets
from paper.latex import canonical
from paper.tables import dictionary_results, readout_tables, steering_main, style_tables, visual_index_size
from paper_test_support import cell_differences, numbers, table_rows

TABLES: dict[str, tuple[Callable[[], str], str, int]] = {
    # key: (renderer, excerpt of the paper, number of numeric tokens in the data rows)
    "tab1": (steering_main.table_tex, "tab1_steering_main.tex", 18 * 12 * 2),
    "tab4": (lambda: dictionary_results.table_tex("sana"), "tab4_sana_dictionaries.tex", 75 * 7 + 15),
    "tab5": (lambda: dictionary_results.table_tex("nitro"), "tab5_nitro_dictionaries.tex", 75 * 7 + 15),
    "tab7": (visual_index_size.table_tex, "tab7_visual_index_size.tex", 15 * 4),
    "tab10": (style_tables.evaluator_tex, "tab10_style_evaluator.tex", 2 * 6),
    "tab11": (style_tables.selection_tex, "tab11_style_selection.tex", 10 * 6),
    "tab13": (style_tables.all_configurations_tex, "tab13_style_all.tex", 30 * 4),
    "tab14": (style_tables.per_style_tex, "tab14_style_per_style.tex", 10 * 8),
    "tab15": (readout_tables.split_tex, "tab15_readout_split.tex", 5 * 5),
    "fig13": (readout_tables.pooling_tex, "fig13b_pooling_sensitivity.tex", 5 * 3),
}

# (row, column, paper, rendered). Table 13, Nitro-1-PixArt JumpReLU LayerNorm,
# control UA: the stored per-style results give exactly 203/400 = 50.75%, a
# rounding tie; the paper printed 50.7 and standard rounding gives 50.8.
KNOWN_DIFFERENCES = {"tab13": [(28, 5, "50.7", "50.8")]}


def _reference(reference_dir: Path, name: str) -> str:
    return (reference_dir / name).read_text(encoding="utf-8")


@pytest.mark.parametrize("key", sorted(TABLES))
def test_every_cell_matches_the_paper_table(key: str, reference_dir: Path) -> None:
    render, name, _ = TABLES[key]
    assert cell_differences(render(), _reference(reference_dir, name)) == KNOWN_DIFFERENCES.get(key, [])


@pytest.mark.parametrize("key", sorted(TABLES))
def test_numeric_cell_count(key: str, reference_dir: Path) -> None:
    render, name, count = TABLES[key]
    reference = numbers(table_rows(_reference(reference_dir, name)))
    rendered = numbers(table_rows(render()))
    # Row labels that are numbers (layers in Tables 4-5, K in Fig. 13b) are counted too.
    assert len(reference) == len(rendered) == count


@pytest.mark.parametrize("key", sorted(set(TABLES) - set(KNOWN_DIFFERENCES)))
def test_latex_equals_the_paper_table(key: str, reference_dir: Path) -> None:
    render, name, _ = TABLES[key]
    assert canonical(render()) == canonical(_reference(reference_dir, name))


def test_most_tables_are_byte_identical(reference_dir: Path) -> None:
    for key in ("tab4", "tab5", "tab7", "tab10", "tab11", "tab14", "tab15", "fig13"):
        render, name, _ = TABLES[key]
        assert render() == _reference(reference_dir, name), key


def test_table_1_bolds_exactly_one_strategy_per_comparison() -> None:
    rows = table_rows(steering_main.table_tex())
    sae_rows = rows[3:]
    assert len(sae_rows) == 15
    for row in sae_rows:
        cells = row[2:]
        for pair in range(0, 12, 4):
            direct, contrastive = cells[pair : pair + 2], cells[pair + 2 : pair + 4]
            for metric in range(2):
                assert (r"\mathbf" in direct[metric]) != (r"\mathbf" in contrastive[metric])


def test_known_table_13_difference_is_a_rounding_tie() -> None:
    values = [
        target.mismatched_ua
        for target in style_targets()
        if (target.model, target.family, target.normalization) == ("nitro", "jumprelu", "layernorm_sqrt_d")
    ]
    exact = sum(Fraction(round(40 * value), 40) for value in values) / len(values)
    assert exact == Fraction(203, 400)
    assert f"{100 * statistics.fmean(values):.1f}" == "50.8"


def test_table_13_selection_rule_picks_the_bold_rows() -> None:
    rows = table_rows(style_tables.all_configurations_tex())
    bold = [row[:2] for row in rows if row[0].startswith(r"\textbf")]
    assert bold == [[r"\textbf{TopK}", r"\textbf{None}"], [r"\textbf{JumpReLU}", r"\textbf{Mean}"]]


def test_table_11_retention_rule_selects_ten_styles() -> None:
    assert style_tables.retained_styles() == [
        "Blossom_Season",
        "Comic_Etch",
        "Mosaic",
        "Neon_Lines",
        "Pencil_Drawing",
        "Pop_Art",
        "Red_Blue_Ink",
        "Ukiyoe",
        "Van_Gogh",
        "Watercolor",
    ]
