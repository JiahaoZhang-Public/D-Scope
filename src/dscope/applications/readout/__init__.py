"""Concept readout (paper Fig. 8b/d, App. G): single-feature readout from frozen SAE activations.

The protocol pools each feature's top-K token activations into an image score,
selects one feature on human-labeled discovery images by AUROC, and evaluates
it on disjoint held-out scenes with scene-clustered bootstrap intervals. Image
generation and activation capture happen elsewhere; these modules consume the
saved activations, scores and labels.

- ``data``: image index, human labels, split checks
- ``pooling``: frozen-SAE token encoding and top-K image pooling
- ``selection``: text-contrast and discovery-AUROC feature selection
- ``metrics``: average-rank AUROC and scene-clustered bootstrap intervals
- ``evaluation``: held-out evaluation and the pooling-size (K) sensitivity tables
- ``run``: the protocol steps behind ``dscope readout`` and the pooled-score file format

Part of ``dscope.applications``; follows the same import rules.
"""

from __future__ import annotations

from dscope.applications.readout.data import LabelPolicy, ReadoutImage, load_index, load_labels, validate_design
from dscope.applications.readout.evaluation import BootstrapConfig, evaluate_readout, k_sensitivity
from dscope.applications.readout.metrics import auroc, auroc_columns, average_ranks, scene_bootstrap_auroc
from dscope.applications.readout.selection import (
    rank_text_contrast,
    select_discovery_feature,
    text_contrast_scores,
)

__all__ = [
    "BootstrapConfig",
    "LabelPolicy",
    "ReadoutImage",
    "auroc",
    "auroc_columns",
    "average_ranks",
    "evaluate_readout",
    "k_sensitivity",
    "load_index",
    "load_labels",
    "rank_text_contrast",
    "scene_bootstrap_auroc",
    "select_discovery_feature",
    "text_contrast_scores",
    "validate_design",
]
