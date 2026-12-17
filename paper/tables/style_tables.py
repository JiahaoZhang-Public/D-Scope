"""Tables 10, 11, 13 and 14: style-suppression evaluator, retained styles and results.

- Table 10: accuracy of the generator-specific style evaluators.
- Table 11: recognition accuracy of the ten styles retained by the rule "at
  least 80% validation and external accuracy for both generators".
- Table 13: UA, IRA, CRA and mismatched-feature (control) UA of all 30
  layer-14 dictionaries; bold rows maximize UA subject to mean IRA and CRA of
  at least 90%.
- Table 14: per-style results of the two bold (representative) dictionaries.

Inputs: ``style_evaluator_summary.csv``, ``style_evaluator_per_class.csv``,
``style_unit_metrics.csv`` and ``style_per_style_metrics.csv``.
"""

from __future__ import annotations

from pathlib import Path

from paper.datasets import (
    FAMILIES,
    INPUTS,
    MODEL_LABELS,
    MODELS,
    style_class_accuracy,
    style_control_ua,
    style_evaluators,
    style_selection,
    style_targets,
    style_unit,
)
from paper.latex import percent, write_tex

OUTPUTS = {
    "tab10": Path("tables") / "tab10_style_evaluator.tex",
    "tab11": Path("tables") / "tab11_style_selection.tex",
    "tab13": Path("tables") / "tab13_style_all.tex",
    "tab14": Path("tables") / "tab14_style_per_style.tex",
}
FAMILY_LABELS = {"vanilla_l1": "L1", "topk": "TopK", "jumprelu": "JumpReLU"}
INPUT_LABELS = {
    "none": "None",
    "mean_center_mean": "Mean",
    "mean_center_geometric_median": "Geo. median",
    "layernorm_sqrt_d": "LayerNorm",
    "rms": "RMS",
}
CAPTION_ALL = (
    r"\caption{Complete style-suppression results (\%). Each row averages ten target styles, five "
    r"generation seeds, and eight objects. UA, IRA, and CRA are measured after targeted intervention; "
    r"control UA uses the cyclic mismatched feature. Bold rows maximize UA subject to mean IRA and CRA of "
    r"at least 90\% within each model. This choice uses the reported evaluation data. Intervals for all "
    r"targeted metrics are shown in Figure~\ref{fig:app-style-configurations}. Mean and Geo.\ median "
    r"denote the two bias-initialization conventions.}"
)

CAPTION_PER = (
    r"\caption{Per-style results for the representative dictionaries (\%). SANA uses TopK without input "
    r"normalization; Nitro uses mean-centered JumpReLU. Each target evaluates 40 target-style, 360 "
    r"retained-style, and 40 plain-object images per intervention condition. Control columns report "
    r"mismatched-feature UA. Mean retention above 90\% does not imply that every target style meets this "
    r"constraint.}"
)

RETENTION_THRESHOLD = 0.8
PRESERVATION_THRESHOLD = 0.9

EVALUATOR = r"""\begin{table}[t]
\centering
\caption{
\textbf{Style-evaluator accuracy (\%).}
Validation contains 2,040 images per generator and the external screen
contains 1,224. External top-1 results compare the released classifier,
the evaluator trained on the other generator, and the matched evaluator.
}
\label{tab:app-style-evaluator}
\small
\setlength{\tabcolsep}{5pt}
\begin{tabular}{@{}lrrrrrr@{}}
\toprule
& \multicolumn{2}{c}{Validation}
& \multicolumn{3}{c}{External Top-1}
& External \\
\cmidrule(lr){2-3}\cmidrule(lr){4-6}
Image domain
& Top-1 & Top-5
& Released & Other & Matched
& Top-5 \\
\midrule
ROWS
\bottomrule
\end{tabular}
\end{table}
"""

SELECTION = r"""\begin{table}[t]
\centering
\caption{
\textbf{Recognition accuracy (\%) for the ten retained styles.}
Style inclusion requires at least 80\% accuracy on both validation and
external images for both generators. Baseline denotes recognition on the
unmodified generations used in the suppression experiment.
}
\label{tab:app-style-selection}
\small
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}lrrrrrr@{}}
\toprule
& \multicolumn{3}{c}{SANA-Sprint}
& \multicolumn{3}{c}{Nitro-1-PixArt} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}
Style & Val. & Ext. & Base. & Val. & Ext. & Base. \\
\midrule
ROWS
\bottomrule
\end{tabular}
\end{table}
"""

ALL_CONFIGURATIONS = r"""\begin{table*}[t]
\centering
CAPTION_ALL
\label{tab:app-style-all}
\small
\setlength{\tabcolsep}{7pt}
\begin{tabular}{llrrrr}
\toprule
SAE family & Input convention & UA $\uparrow$ & IRA $\uparrow$ & CRA $\uparrow$ & Control UA \\
\midrule
ROWS
\bottomrule
\end{tabular}
\end{table*}
"""

PER_STYLE = r"""\begin{table*}[!t]
\centering
CAPTION_PER
\label{tab:app-style-per-style}
\small
\setlength{\tabcolsep}{5pt}
\begin{tabular}{lrrrrrrrr}
\toprule
 & \multicolumn{4}{c}{SANA-Sprint} & \multicolumn{4}{c}{Nitro-1-PixArt} \\
\cmidrule(lr){2-5}\cmidrule(lr){6-9}
Target style & UA & IRA & CRA & Control & UA & IRA & CRA & Control \\
\midrule
ROWS
\bottomrule
\end{tabular}
\end{table*}
"""


def style_name(style: str) -> str:
    """Display name of a style key (``Blossom_Season`` -> ``Blossom Season``)."""
    return style.replace("_", " ")


def retained_styles() -> list[str]:
    """Styles with at least 80% validation and external accuracy for both generators."""
    accuracy = style_class_accuracy()
    classes = sorted({name for _, name in accuracy})
    return [
        name
        for name in classes
        if all(min(accuracy[(model, name)]) >= RETENTION_THRESHOLD for model in MODELS if (model, name) in accuracy)
        and all((model, name) in accuracy for model in MODELS)
    ]


def baseline_accuracy(model: str, style: str) -> float:
    """Recognition of ``style`` on the unmodified suppression generations of ``model``."""
    values = {target.baseline_accuracy for target in style_targets() if (target.model, target.style) == (model, style)}
    if len(values) != 1:
        raise ValueError(f"baseline accuracy of {model}/{style} differs across dictionaries: {sorted(values)}")
    return values.pop()


def evaluator_tex() -> str:
    """Table 10."""
    rows = []
    for model in MODELS:
        evaluator = style_evaluators()[model]
        values = [
            evaluator.validation_top1,
            evaluator.validation_top5,
            evaluator.released_external_top1,
            evaluator.other_external_top1,
            evaluator.external_top1,
            evaluator.external_top5,
        ]
        rows.append(f"{MODEL_LABELS[model]:<14} & " + " & ".join(percent(value) for value in values) + r" \\")
    return EVALUATOR.replace("ROWS", "\n".join(rows))


def selection_tex() -> str:
    """Table 11."""
    accuracy = style_class_accuracy()
    rows = []
    for style in retained_styles():
        values = []
        for model in MODELS:
            validation, external = accuracy[(model, style)]
            values += [validation, external, baseline_accuracy(model, style)]
        rows.append(style_name(style) + " & " + " & ".join(percent(value) for value in values) + r" \\")
    return SELECTION.replace("ROWS", "\n".join(rows))


def all_configurations_tex() -> str:
    """Table 13."""
    rows = []
    for model_index, model in enumerate(MODELS):
        if model_index:
            rows.append(r"\midrule")
        rows.append(rf"\multicolumn{{6}}{{l}}{{\textbf{{{MODEL_LABELS[model]}}}}} \\")
        selected = style_selection(model, PRESERVATION_THRESHOLD)
        for family in FAMILIES:
            for normalization in INPUTS:
                unit = style_unit(model, family, normalization)
                cells = [
                    FAMILY_LABELS[family],
                    INPUT_LABELS[normalization],
                    percent(unit.ua),
                    percent(unit.ira),
                    percent(unit.cra),
                    percent(style_control_ua(model, family, normalization)),
                ]
                if unit == selected:
                    cells = [rf"\textbf{{{cell}}}" for cell in cells]
                rows.append(" & ".join(cells) + r" \\")
    return ALL_CONFIGURATIONS.replace("CAPTION_ALL", CAPTION_ALL).replace("ROWS", "\n".join(rows))


def per_style_tex() -> str:
    """Table 14."""
    selected = {model: style_selection(model, PRESERVATION_THRESHOLD) for model in MODELS}
    by_key = {(target.model, target.family, target.normalization, target.style): target for target in style_targets()}
    styles = sorted({target.style for target in style_targets()})
    rows = []
    for style in styles:
        values = []
        for model in MODELS:
            unit = selected[model]
            target = by_key[(model, unit.family, unit.normalization, style)]
            values += [target.ua, target.ira, target.cra, target.mismatched_ua]
        rows.append(style_name(style) + " & " + " & ".join(percent(value) for value in values) + r" \\")
    return PER_STYLE.replace("CAPTION_PER", CAPTION_PER).replace("ROWS", "\n".join(rows))


def render(out_dir: Path, tables: tuple[str, ...] = ("tab10", "tab11", "tab13", "tab14")) -> list[Path]:
    """Write the requested style tables under ``out_dir/tables``."""
    builders = {"tab10": evaluator_tex, "tab11": selection_tex, "tab13": all_configurations_tex, "tab14": per_style_tex}
    return [write_tex(out_dir / OUTPUTS[key], builders[key]()) for key in tables]
