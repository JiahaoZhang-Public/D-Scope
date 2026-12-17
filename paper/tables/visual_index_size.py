"""Table 7: visual index size of the 30 layer-14 dictionaries.

A feature enters the visual index when all J = 64 of its evidence activations
are positive. Cells show indexed features and their share of the 18,432
dictionary features. Input: ``visual_index_sizes.csv``.
"""

from __future__ import annotations

from pathlib import Path

from paper.datasets import FAMILIES, INPUTS, MODELS, IndexSize, visual_index_sizes
from paper.latex import INPUT_LABELS, percent, thousands, write_tex

OUTPUT = Path("tables") / "tab7_visual_index_size.tex"
FAMILY_LABELS = {"vanilla_l1": "L1", "topk": "TopK", "jumprelu": "JumpReLU"}

CAPTION = (
    r"\caption{\textbf{Visual index size.} Indexed features out of 18,432 in each layer-14 dictionary, "
    r"with percentages in parentheses. Retrieval considers only indexed features; the SANA teacher uses "
    r"the SANA-Sprint indices.}"
)

HEADER = r"""\begin{table}[t]
\centering
CAPTION
\label{tab:visual-index-size}
\small
\begin{tabular}{@{}llrr@{}}
\toprule
SAE & Input & SANA-Sprint & Nitro-1-PixArt \\
\midrule
"""

FOOTER = r"""\bottomrule
\end{tabular}
\end{table}
"""


def cell(size: IndexSize) -> str:
    """``indexed (share %)`` for one dictionary."""
    return f"{thousands(size.indexed_features)} ({percent(size.indexed_features / size.dictionary_features)})"


def table_tex() -> str:
    """The complete ``table`` environment of Table 7."""
    sizes = {(size.model, size.family, size.normalization): size for size in visual_index_sizes()}
    lines = [HEADER.replace("CAPTION", CAPTION).rstrip("\n")]
    for family_index, family in enumerate(FAMILIES):
        if family_index:
            lines.append(r"\midrule")
        for index, normalization in enumerate(INPUTS):
            label = FAMILY_LABELS[family] if index == 0 else ""
            input_label = INPUT_LABELS[normalization].replace(". ", ".\\ ")
            values = [cell(sizes[(model, family, normalization)]) for model in MODELS]
            lines.append(f"{label} & {input_label} & {values[0]} & {values[1]} \\\\")
    return "\n".join(lines) + "\n" + FOOTER


def render(out_dir: Path) -> list[Path]:
    """Write ``tables/tab7_visual_index_size.tex`` under ``out_dir``."""
    return [write_tex(out_dir / OUTPUT, table_tex())]
