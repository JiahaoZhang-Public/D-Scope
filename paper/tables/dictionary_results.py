"""Tables 4 and 5: complete dictionary-evaluation results for SANA-Sprint and Nitro-1-PixArt.

One row per dictionary (5 layers x 3 families x 5 input settings): SAE
input-space and raw-space EV, mean L0, dictionary utilization, evidence
coverage, and DINOv3 / SigLIP 2 coherence. N/A marks raw-space EV of the
LayerNorm setting and coherence of dictionaries without eligible features.
Input: ``dictionary_metrics.csv``.
"""

from __future__ import annotations

from pathlib import Path

from paper.datasets import FAMILIES, INPUTS, LAYERS, MODEL_LABELS, DictionaryUnit, dictionary_unit
from paper.latex import INPUT_LABELS, fixed, percent, write_tex

OUTPUTS = {
    "sana": Path("tables") / "tab4_sana_dictionaries.tex",
    "nitro": Path("tables") / "tab5_nitro_dictionaries.tex",
}
LABELS = {"sana": "tab:app-sae-sana-results", "nitro": "tab:app-sae-nitro-results"}
FAMILY_LABELS = {"vanilla_l1": "L1", "topk": "TopK", "jumprelu": "JumpReLU"}
COLUMNS = r"Layer & SAE & Input & EV (input) & EV (raw) & Mean $\ell_0$ & Util. (\%) & Cov. (\%) & DINO & SigLIP \\"

HEADER = r"""\begingroup
\footnotesize
\setlength{\tabcolsep}{3pt}
\renewcommand{\arraystretch}{1.05}
\begin{longtable}{@{}rllrrrrrrr@{}}
\caption{\textbf{Complete SAE results for MODEL.}}\label{LABEL}\\
\toprule
COLUMNS
\midrule
\endfirsthead
\multicolumn{10}{@{}l}{\tablename\ \thetable\ (continued)}\\
\toprule
COLUMNS
\midrule
\endhead
\midrule
\multicolumn{10}{r@{}}{\textit{Continued on next page.}}\\
\endfoot
\bottomrule
\endlastfoot
"""

FOOTER = r"""\end{longtable}
\endgroup
"""


def _optional(value: float | None, digits: int) -> str:
    return "N/A" if value is None else fixed(value, digits)


def cells(unit: DictionaryUnit) -> list[str]:
    """The seven metric cells of one dictionary."""
    return [
        fixed(unit.ev_input, 4),
        _optional(unit.ev_raw, 4),
        fixed(unit.l0, 1),
        percent(unit.utilization),
        percent(unit.coverage),
        _optional(unit.dino, 3),
        _optional(unit.siglip, 3),
    ]


def table_tex(model: str) -> str:
    """The complete longtable of one generator."""
    header = HEADER.replace("COLUMNS", COLUMNS).replace("MODEL", MODEL_LABELS[model]).replace("LABEL", LABELS[model])
    lines = [header.rstrip("\n")]
    for layer_index, layer in enumerate(LAYERS):
        if layer_index:
            lines.append(r"\midrule")
        for family in FAMILIES:
            lines.append(r"\addlinespace[2pt]")
            for index, normalization in enumerate(INPUTS):
                unit = dictionary_unit(model, layer, family, normalization)
                lead = f"{layer} & {FAMILY_LABELS[family]} & " if index == 0 else " & & "
                end = r" \\*" if index < len(INPUTS) - 1 else r" \\"
                lines.append(lead + " & ".join([INPUT_LABELS[normalization], *cells(unit)]) + end)
    return "\n".join(lines) + "\n" + FOOTER


def render(out_dir: Path, models: tuple[str, ...] = ("sana", "nitro")) -> list[Path]:
    """Write Table 4 (``sana``) and/or Table 5 (``nitro``) under ``out_dir/tables``."""
    return [write_tex(out_dir / OUTPUTS[model], table_tex(model)) for model in models]
