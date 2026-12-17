"""Table 1: the complete fine-grained steering benchmark (all 15 layer-14 dictionaries).

Each cell is the mean and sample SD over three generation-seed means of Region
SigLIP delta or LPIPS-out, multiplied by 1,000. Bold marks the better retrieval
strategy within each dictionary, environment and metric, compared on unrounded
means. Input: ``steering_per_seed_metrics.csv`` (stratum ``all``/``all``).
"""

from __future__ import annotations

from pathlib import Path

from paper.datasets import ENVIRONMENTS, FAMILIES, INPUTS, REFERENCE_METHODS, MethodKey, SeedSummary, steering_summary
from paper.latex import INPUT_LABELS, fixed, write_tex

OUTPUT = Path("tables") / "tab1_steering_main.tex"
FAMILY_LABELS = {"vanilla_l1": "L1", "topk": "TopK", "jumprelu": "JumpReLU"}
REFERENCE_LABELS = {"no_intervention": "No intervention", "prompt_rewrite": "Oracle Prompt", "dense": "Oracle Dense"}
METRICS = ("region_delta", "lpips_out")

HEADER = r"""\begin{table*}[t]
\centering
\caption{
\textbf{Complete fine-grained steering benchmark.}
We evaluate all 15 middle-layer SAE configurations with direct and
contrastive retrieval in three model environments; the SANA teacher reuses
the student-trained SANA dictionaries.
Region SigLIP improvement ($\Delta\uparrow$) and LPIPS-out ($\downarrow$)
are reported as mean $\pm$ sample SD across three generation-seed means,
with both metrics and SDs multiplied by $10^3$.
For each swept method and case-seed pair, steering strength maximizes
Region SigLIP $\Delta$; LPIPS-out is measured on the same output.
Oracle Prompt uses the target prompt, while Oracle Dense uses the
source-target activation difference.
\textbf{Bold} denotes the better retrieval strategy within each
dictionary, model, and metric based on unrounded means.
}
\label{tab:steering-main}

\begingroup
\fontsize{8.5}{10}\selectfont
\setlength{\tabcolsep}{2.8pt}
\renewcommand{\arraystretch}{1.06}

\newcommand{\SteeringResult}[2]{%
    \ensuremath{#1{\scriptstyle\,\pm\,#2}}%
}

\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}llrrrrrrrrrrrr@{}}
\toprule
& &
\multicolumn{4}{c}{SANA Student} &
\multicolumn{4}{c}{Nitro Student} &
\multicolumn{4}{c}{SANA Teacher}
\\
\cmidrule(lr){3-6}
\cmidrule(lr){7-10}
\cmidrule(lr){11-14}

& &
\multicolumn{2}{c}{Direct} &
\multicolumn{2}{c}{Contrastive} &
\multicolumn{2}{c}{Direct} &
\multicolumn{2}{c}{Contrastive} &
\multicolumn{2}{c}{Direct} &
\multicolumn{2}{c}{Contrastive}
\\
\cmidrule(lr){3-4}
\cmidrule(lr){5-6}
\cmidrule(lr){7-8}
\cmidrule(lr){9-10}
\cmidrule(lr){11-12}
\cmidrule(lr){13-14}

Method & Input &
\multicolumn{1}{c}{$\Delta\uparrow$} &
\multicolumn{1}{c}{LPIPS$\downarrow$} &
\multicolumn{1}{c}{$\Delta\uparrow$} &
\multicolumn{1}{c}{LPIPS$\downarrow$} &
\multicolumn{1}{c}{$\Delta\uparrow$} &
\multicolumn{1}{c}{LPIPS$\downarrow$} &
\multicolumn{1}{c}{$\Delta\uparrow$} &
\multicolumn{1}{c}{LPIPS$\downarrow$} &
\multicolumn{1}{c}{$\Delta\uparrow$} &
\multicolumn{1}{c}{LPIPS$\downarrow$} &
\multicolumn{1}{c}{$\Delta\uparrow$} &
\multicolumn{1}{c}{LPIPS$\downarrow$}
\\
\midrule
"""

FOOTER = r"""\bottomrule
\end{tabular}%
}

\endgroup
\end{table*}
"""


def _metric(summary: SeedSummary, metric: str) -> tuple[float, float]:
    if metric == "region_delta":
        return summary.region_delta_mean, summary.region_delta_sd
    return summary.lpips_out_mean, summary.lpips_out_sd


def _better(mean: float, other: float, metric: str) -> bool:
    return mean > other if metric == "region_delta" else mean < other


def cell(mean: float, sd: float, bold: bool = False) -> str:
    """One ``\\SteeringResult`` cell; values are scaled by 1,000."""
    value = fixed(1000.0 * mean, 1)
    if bold:
        value = rf"\mathbf{{{value}}}"
    return rf"\SteeringResult{{{value}}}{{{fixed(1000.0 * sd, 1)}}}"


def row_cells(summaries: dict[MethodKey, SeedSummary], family: str, normalization: str) -> list[str]:
    """The 12 value cells of one table row: 3 environments x 2 retrievals x 2 metrics.

    Reference methods (No intervention, Oracle Prompt, Oracle Dense) have no
    retrieval; their values are repeated in the Direct and Contrastive columns.
    """
    reference = family in REFERENCE_METHODS
    cells: list[str] = []
    for environment in ENVIRONMENTS:
        for retrieval in ("direct", "contrastive"):
            if reference:
                summary = summaries[(environment, family, "shared", "shared")]
                cells.extend(cell(*_metric(summary, metric)) for metric in METRICS)
                continue
            summary = summaries[(environment, family, normalization, retrieval)]
            other = "contrastive" if retrieval == "direct" else "direct"
            comparator = summaries[(environment, family, normalization, other)]
            for metric in METRICS:
                mean, sd = _metric(summary, metric)
                cells.append(cell(mean, sd, _better(mean, _metric(comparator, metric)[0], metric)))
    return cells


def _row(label: str, input_label: str, cells: list[str]) -> str:
    lead = f"{label} & " if label else "& "
    return f"{lead}{input_label} &\n" + " &\n".join(cells) + "\n\\\\\n"


def table_tex() -> str:
    """The complete ``table*`` environment of Table 1."""
    summaries = steering_summary("all", "all")
    parts = [HEADER, "\n"]
    for method in REFERENCE_METHODS:
        parts.append(_row(REFERENCE_LABELS[method], "--", row_cells(summaries, method, "shared")) + "\n")
    for family in FAMILIES:
        parts.append("\\midrule\n\n")
        for index, normalization in enumerate(INPUTS):
            label = FAMILY_LABELS[family] if index == 0 else ""
            parts.append(_row(label, INPUT_LABELS[normalization], row_cells(summaries, family, normalization)) + "\n")
    parts.append(FOOTER)
    return "".join(parts)


def render(out_dir: Path) -> list[Path]:
    """Write ``tables/tab1_steering_main.tex`` under ``out_dir``."""
    return [write_tex(out_dir / OUTPUT, table_tex())]
