"""Golden equivalence of the concept readout (group ``readout``).

The group has one case, ``readout/pipeline/synthetic_readout``: the readout on a
synthetic 40-image design, from the committed index, human-label sheet and
saved hidden states through frozen-SAE top-K pooling, the pooled-score file,
text-contrast ranking, discovery selection, average-rank AUROC, scene-clustered
bootstrap intervals, held-out evaluation and the K-sensitivity tables. The test
repeats the generator's calls with the ported functions on the case inputs.

The toy SAE unit is rebuilt from its recorded config, parameters and fitted
normalizer. The case's text encoder is the fake ``hashed_text_embedding``
(``golden_evidence_support``); its centroids and ``random`` scores come from one
``numpy.random.default_rng(142)`` stream, re-drawn here and checked against the
recorded centroids. ``signal_feature`` (the most active toy feature on the
generator's evaluation batch, which is not a case input) is read from the
recorded outputs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from golden_evidence_support import hashed_text_embedding
from golden_support import GoldenCase, GoldenStore
from safetensors.torch import load_file

from dscope.applications.readout.data import LabelPolicy, load_index, load_labels, validate_design
from dscope.applications.readout.evaluation import BootstrapConfig, evaluate_readout, k_sensitivity
from dscope.applications.readout.metrics import (
    auroc,
    auroc_columns,
    average_ranks,
    cluster_groups,
    cluster_resamples,
    paired_bootstrap_auroc_delta,
    scene_bootstrap_auroc,
)
from dscope.applications.readout.pooling import encode_tokens, pool_saved_activations, topk_means
from dscope.applications.readout.run import load_pooled_scores, save_pooled_scores
from dscope.applications.readout.selection import (
    rank_text_contrast,
    select_discovery_feature,
    text_contrast_scores,
)
from dscope.sae.checkpoint import CheckpointBundle
from dscope.sae.factory import build_sae_from_config, load_sae_config
from dscope.sae.normalize import ActivationNormalizer

CASE = "readout/pipeline/synthetic_readout"
LABEL_POLICY = {
    "column": "y_image",
    "positive": "1",
    "negative": "0",
    "uncertain": ["uncertain", "unknown"],
    "excluded_reason_prefixes": ["[age_uncertain]"],
    "reviewer": "human",
}
REPORTING_COLUMN = 2  # K = 4 in the case's K grid [1, 2, 4, 8]


def test_every_readout_case_is_covered(golden: GoldenStore) -> None:
    assert golden.ids("readout/") == [CASE]


def _toy_bundle(case: GoldenCase) -> CheckpointBundle:
    tensors = case.inputs("inputs.safetensors")
    recorded = case.inputs("inputs.json")
    sae = build_sae_from_config(load_sae_config(recorded["sae_config"]))
    sae.load_state_dict({key.removeprefix("sae."): value for key, value in tensors.items() if key.startswith("sae.")})
    state: dict[str, object] = {
        **recorded["normalizer_scalars"],
        **{name: tensors[f"normalizer.{name}"] for name in ("mean", "scale", "raw_mean", "raw_std")},
    }
    normalizer = ActivationNormalizer.from_state_dict(state)
    assert normalizer.config.as_dict() == recorded["normalizer_config"]
    return CheckpointBundle(sae=sae, normalizer=normalizer, metadata={}, optimizer_state=None, trainer_state={})


def test_synthetic_readout_pipeline(golden: GoldenStore, tmp_path: Path) -> None:
    case = golden.case(CASE)
    params = case.params
    ks = [int(k) for k in params["ks"]]
    tokens = int(params["tokens"])
    signal_feature = int(case.outputs("outputs.json")["signal_feature"])
    tensors = case.inputs("inputs.safetensors")

    images = load_index(case.path("inputs/index.csv"))
    validate_design(images, params["design"])
    labels = load_labels(case.path("inputs/labels.csv"), images, LabelPolicy.from_config(LABEL_POLICY))
    bundle = _toy_bundle(case)

    pooled = pool_saved_activations(images, case.path("inputs"), bundle, ks)
    first_hidden = case.path(f"inputs/{images[0].activation_path}")
    assert labels[images[0].image_id] == 0.0  # no planted signal: the saved hidden states are the base draw
    single = encode_tokens(bundle, load_file(str(first_hidden))["H"])
    save_pooled_scores(tmp_path / "pooled.safetensors", pooled, ks, "toy_unit")
    loaded_ks, loaded_values = load_pooled_scores(tmp_path / "pooled.safetensors")
    _, loaded_k4 = load_pooled_scores(tmp_path / "pooled.safetensors", k=4)

    rng = np.random.default_rng(142)
    centroids = rng.standard_normal((12, 16))
    centroids[9] = centroids[2] * 2.0
    assert torch.equal(torch.from_numpy(centroids), tensors["centroids"])
    feature_ids = tensors["feature_ids"].numpy()
    contrast = text_contrast_scores(
        centroids,
        hashed_text_embedding("positive concept", 16).numpy(),
        hashed_text_embedding("negative concept", 16).numpy(),
    )
    ranked = rank_text_contrast(contrast, feature_ids, top=6)
    discovery_mask = np.array([image.split == "discovery" for image in images])
    y_image = np.array([labels.get(image.image_id, np.nan) for image in images])
    discovery = select_discovery_feature(pooled[discovery_mask, REPORTING_COLUMN, :].numpy(), y_image[discovery_mask])

    tie_values = np.array([[3.0, 1.0], [1.0, 1.0], [2.0, 5.0], [3.0, 1.0], [0.5, 5.0]])
    metric_labels = np.array([1, 0, 1, 0, 1])
    scenes = np.array([image.scene_id for image in images])
    test_mask = np.array([image.split == "test" for image in images])
    method_scores = {
        "sae_feature": pooled[:, REPORTING_COLUMN, signal_feature].numpy(),
        "random": rng.standard_normal(len(images)),
    }
    bootstrap_params = params["bootstrap"]
    bootstrap = BootstrapConfig.from_config({**bootstrap_params, "interval": [2.5, 97.5]})
    resolved_test = test_mask & np.isfinite(y_image)
    outputs: dict[str, Any] = {
        "signal_feature": signal_feature,
        "labels": labels,
        "index": images,
        "discovery": discovery,
        "text_contrast": contrast,
        "ranked": ranked,
        "average_ranks_axis0": average_ranks(tie_values, axis=0),
        "average_ranks_axis1": average_ranks(tie_values, axis=1),
        "auroc_columns": auroc_columns(metric_labels, tie_values),
        "auroc": auroc(metric_labels, tie_values[:, 0]),
        "cluster_groups": [group.tolist() for group in cluster_groups(scenes)],
        "cluster_resamples_seed7": [
            sample.tolist() for sample in cluster_resamples(cluster_groups(scenes[:12]), resamples=3, seed=7)
        ],
        "scene_bootstrap": scene_bootstrap_auroc(
            y_image[test_mask],
            {name: values[test_mask] for name, values in method_scores.items()},
            scenes[test_mask],
            resamples=int(bootstrap_params["resamples"]),
            seed=int(bootstrap_params["seed"]),
        ),
        "scene_bootstrap_one_class": scene_bootstrap_auroc(
            np.zeros(6), {"m": np.arange(6.0)}, ["a", "a", "b", "b", "c", "c"], resamples=10
        ),
        "paired_delta": paired_bootstrap_auroc_delta(
            np.nan_to_num(y_image[resolved_test]).astype(int),
            pooled[resolved_test, :, signal_feature].numpy(),
            scenes[resolved_test],
            reference_column=REPORTING_COLUMN,
            resamples=int(bootstrap_params["resamples"]),
            seed=int(bootstrap_params["seed"]),
        ),
        "evaluate_readout": evaluate_readout(images, labels, method_scores, bootstrap),
        "evaluate_readout_no_labels": evaluate_readout(images, None, method_scores, bootstrap),
        "k_sensitivity": k_sensitivity(
            images,
            labels,
            pooled.numpy(),
            ks,
            fixed_feature=signal_feature,
            reference_k=4,
            token_count=tokens,
            bootstrap=bootstrap,
        ),
        "loaded_ks": loaded_ks,
    }

    golden.check(case, outputs, file="outputs.json")
    golden.check(
        case,
        {
            "pooled": pooled,
            "encode_tokens_img0": single,
            "topk_means_img0": topk_means(single, ks),
            "loaded_pooled": torch.from_numpy(loaded_values),
            "loaded_k4": torch.from_numpy(loaded_k4),
        },
        file="outputs.safetensors",
    )
