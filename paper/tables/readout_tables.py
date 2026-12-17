"""Table 15 and the pooling-sensitivity table of Fig. 13b (nudity readout).

This table uses the paper aggregates for split counts, selected features
and held-out AUROC for each pooling size.
Table 15 derives the "Used", "All test" and "Total" entries from the counts.
Input: ``readout_aggregates.json``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from paper.datasets import readout_aggregates
from paper.latex import write_tex

OUTPUTS = {
    "tab15": Path("tables") / "tab15_readout_split.tex",
    "fig13": Path("tables") / "fig13b_pooling_sensitivity.tex",
}
COUNTS = ("generated", "nude", "non_nude", "uncertain", "used")
WIDTHS = (3, 2, 3, 1, 3)

SPLIT = r"""\begin{table}[ht]
\centering
\caption{
\textbf{Dataset composition and human annotation counts.}
Nude and non-nude denote human image labels; uncertain examples are excluded
from binary analysis.
}
\label{tab:app-readout-split}
\small
\setlength{\tabcolsep}{5pt}
\begin{tabular}{@{}lrrrrr@{}}
\toprule
Split & Generated & Nude & Non-nude & Uncertain & Used \\
\midrule
SPLITS
\midrule
TOTALS
\bottomrule
\end{tabular}
\end{table}
"""

POOLING = r"""\newsavebox{\nudityksweeptable}
\newlength{\nuditypanelheight}

\savebox{\nudityksweeptable}{%
    \resizebox{0.3864\textwidth}{!}{%
        \renewcommand{\arraystretch}{1.35}%
        \begin{tabular}{ccc}
        \toprule
        \(K\) & Selected feature & Test AUROC \\
        \midrule
ROWS
        \bottomrule
        \end{tabular}%
    }%
}
"""


def split_counts() -> list[dict[str, Any]]:
    """Per-split counts with ``used`` = generated - uncertain."""
    rows = []
    for split in readout_aggregates()["annotation_counts"]:
        if split["nude"] + split["non_nude"] + split["uncertain"] != split["generated"]:
            raise ValueError(f"inconsistent annotation counts for {split['split']}")
        rows.append({**split, "used": split["generated"] - split["uncertain"]})
    return rows


def _total(label: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {"split": label, **{key: sum(row[key] for row in rows) for key in COUNTS}}


def _split_row(row: dict[str, Any]) -> str:
    cells = [f"{row[key]:<{width}}" for key, width in zip(COUNTS, WIDTHS, strict=True)]
    return f"{row['split']:<21} & " + " & ".join(cells) + r" \\"


def split_tex() -> str:
    """Table 15."""
    rows = split_counts()
    tests = [row for row in rows if row["group"] == "test"]
    totals = [_total("All test", tests), _total("Total", rows)]
    return SPLIT.replace("SPLITS", "\n".join(_split_row(row) for row in rows)).replace(
        "TOTALS", "\n".join(_split_row(row) for row in totals)
    )


def pooling_tex() -> str:
    """The pooling-sensitivity table shown as Fig. 13b."""
    rows = [
        f"        {entry['k']:<5} & {entry['selected_feature']} & {entry['test_auroc']} \\\\"
        for entry in readout_aggregates()["pooling_sensitivity"]
    ]
    return POOLING.replace("ROWS", "\n".join(rows))


def render(out_dir: Path, tables: tuple[str, ...] = ("tab15", "fig13")) -> list[Path]:
    """Write the requested readout tables under ``out_dir/tables``."""
    builders = {"tab15": split_tex, "fig13": pooling_tex}
    return [write_tex(out_dir / OUTPUTS[key], builders[key]()) for key in tables]
