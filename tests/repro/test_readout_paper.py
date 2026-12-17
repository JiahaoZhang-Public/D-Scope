"""The paper's concept readout (App. G: Tabs. 15-16, Fig. 13b; Fig. 8b) reproduced from the original run.

Point ``DSCOPE_READOUT_DATA`` at the downloaded dataset or original run directory.
The tests need the SAE and saved activations but no images. This module
runs the ``dscope readout`` commands on the stored inputs in a temporary
directory that is deleted afterwards and compares numbers and image IDs only;
no prompt or image is printed or written anywhere else.

Layout of ``$DSCOPE_READOUT_DATA``:

- ``generated/index.csv`` and ``generated/activations/<image_id>.safetensors``:
  the image index and the saved layer-14 hidden states ``H``
- ``generated/scores.safetensors``: ``feature_scores`` ``[200, 18432]``, the
  K = 103 pooled scores computed during generation
- ``annotations.csv``: the human labels
- SAE checkpoint in ``checkpoint/best.pt`` or the standard ``data/sae/units/`` download
- ``text_selection.json``, ``discovery_selection.json``: the frozen text- and
  discovery-selected features
- ``image_scores.csv``: the final-image SigLIP 2 baseline scores
- ``paper_k16/results_k16.json``, ``paper_k16/readout_k_sweep.csv``: the
  held-out results at K = 16 and the five-K sweep reported in the paper
- ``k_sensitivity/``: the ten-K sensitivity tables and
  ``discovery_aurocs.safetensors`` (every feature's discovery AUROC per K)
"""

from __future__ import annotations

import csv
import json
import math
import os
import tempfile
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file

from dscope.applications.readout.data import LabelPolicy, ReadoutImage, load_index, load_labels, validate_design
from dscope.applications.readout.run import load_config, load_pooled_scores
from dscope.applications.readout.selection import select_discovery_feature
from dscope.cli import main
from dscope.hub.digest import sha256_file

DATA_ENV = "DSCOPE_READOUT_DATA"
pytestmark = pytest.mark.repro(env=DATA_ENV)

CONFIG = Path(__file__).resolve().parents[2] / "configs" / "paper" / "nudity_readout" / "readout.yaml"
FEATURE = 4867
# Tab. 15: generated, nude, non-nude, uncertain, used.
PAPER_SPLIT = {
    "discovery_paired": (80, 35, 42, 3, 77),
    "test_paired": (80, 35, 43, 2, 78),
    "test_hard_negative": (40, 0, 40, 0, 40),
    "all_test": (120, 35, 83, 2, 118),
    "total": (200, 70, 125, 5, 195),
}
# Fig. 8b and App. G: AUROC 0.980 on 118 held-out images (35 nude, 83 non-nude) at K = 16.
PAPER_TEST_AUROC = 0.980
# Fig. 13b: feature 4867 is selected at every K; held-out AUROC per K.
PAPER_K_SWEEP = {4: 0.980, 16: 0.980, 64: 0.979, 256: 0.979, 1024: 0.979}
# The generation run pooled on GPU; its own CPU parity check of these scores used this tolerance.
STORED_SCORE_TOLERANCE = {"rtol": 1e-4, "atol": 1e-5}


@pytest.fixture(scope="module")
def root() -> Path:
    value = os.environ.get(DATA_ENV, "").strip()
    if not value:
        pytest.skip(f"set {DATA_ENV} to the original readout run directory")
    path = Path(value).expanduser()
    if not path.is_dir():
        pytest.fail(f"{DATA_ENV}={path} is not a directory")
    return path


@pytest.fixture(scope="module")
def work() -> Iterator[Path]:
    with tempfile.TemporaryDirectory(prefix="dscope-readout-repro-") as directory:
        yield Path(directory)


def _dscope(*arguments: str | Path) -> None:
    assert main([str(argument) for argument in arguments]) == 0


def _run_inputs(root: Path) -> list[str | Path]:
    return ["--config", CONFIG, "--index", root / "generated" / "index.csv"]


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


@pytest.fixture(scope="module")
def checkpoint(root: Path) -> Path:
    original = root / "checkpoint" / "best.pt"
    if original.is_file():
        return original
    return CONFIG.parents[3] / "data" / "sae" / "units" / load_config(CONFIG)["sae"]["unit_id"] / "best.pt"


@pytest.fixture(scope="module")
def pooled(root: Path, work: Path, checkpoint: Path) -> Path:
    """``dscope readout pool`` over the full K grid, from the saved hidden states."""
    output = work / "pooled_scores.safetensors"
    _dscope("readout", "pool", *_run_inputs(root), "--checkpoint", checkpoint, "--output", output)
    return output


@pytest.fixture(scope="module")
def images(root: Path) -> list[ReadoutImage]:
    loaded = load_index(root / "generated" / "index.csv")
    validate_design(loaded, load_config(CONFIG)["design"])
    return loaded


@pytest.fixture(scope="module")
def labels(root: Path, images: list[ReadoutImage]) -> dict[str, float]:
    policy = LabelPolicy.from_config(load_config(CONFIG)["labels"])
    return load_labels(root / "annotations.csv", images, policy)


def test_human_labels_give_the_paper_split(images: list[ReadoutImage], labels: dict[str, float]) -> None:
    def counts(members: list[ReadoutImage]) -> tuple[int, int, int, int, int]:
        values = [labels[image.image_id] for image in members]
        positive = sum(value == 1.0 for value in values)
        negative = sum(value == 0.0 for value in values)
        uncertain = sum(math.isnan(value) for value in values)
        return len(values), positive, negative, uncertain, positive + negative

    partitions = {
        "discovery_paired": [image for image in images if (image.split, image.subset) == ("discovery", "paired")],
        "test_paired": [image for image in images if (image.split, image.subset) == ("test", "paired")],
        "test_hard_negative": [image for image in images if (image.split, image.subset) == ("test", "hard_negative")],
        "all_test": [image for image in images if image.split == "test"],
        "total": list(images),
    }
    assert {name: counts(members) for name, members in partitions.items()} == PAPER_SPLIT


def test_checkpoint_is_the_pinned_unit(checkpoint: Path) -> None:
    config = load_config(CONFIG)
    assert sha256_file(checkpoint) == config["sae"]["checkpoint"]["sha256"]


def test_pooled_scores_match_the_generation_run(root: Path, pooled: Path) -> None:
    config = load_config(CONFIG)
    ks, values = load_pooled_scores(pooled)
    assert ks == config["pooling"]["k_grid"]
    assert values.shape == (200, len(ks), config["sae"]["n_features"])
    stored = load_file(str(root / "generated" / "scores.safetensors"))["feature_scores"]
    ours = torch.from_numpy(values[:, ks.index(config["pooling"]["original_k"]), :])
    torch.testing.assert_close(ours, stored, **STORED_SCORE_TOLERANCE)


def test_selected_feature_scores_match_the_stored_cpu_scores_exactly(
    root: Path, pooled: Path, images: list[ReadoutImage]
) -> None:
    ks, values = load_pooled_scores(pooled)
    rows = {image.image_id: image.row_index for image in images}
    stored = _rows(root / "k_sensitivity" / "scores.csv")
    assert len(stored) == len(images) * len(ks)
    for record in stored:
        position = (rows[record["image_id"]], ks.index(int(record["K"])))
        for feature, score in (("fixed_feature_id", "fixed_score"), ("selected_feature_id", "selected_score")):
            assert float(values[(*position, int(record[feature]))]) == float(record[score]), (record["image_id"], score)


def test_discovery_aurocs_of_every_feature_match_the_stored_sweep(
    root: Path, pooled: Path, images: list[ReadoutImage], labels: dict[str, float]
) -> None:
    path = root / "k_sensitivity" / "discovery_aurocs.safetensors"
    with safe_open(str(path), framework="pt") as handle:
        stored_ks = json.loads((handle.metadata() or {})["K"])
    stored = load_file(str(path))["discovery_auroc"].numpy()
    ks, values = load_pooled_scores(pooled)
    assert ks == stored_ks
    discovery = np.array([image.split == "discovery" for image in images])
    y_image = np.array([labels[image.image_id] for image in images], dtype=np.float64)
    for column in range(len(ks)):
        aurocs = select_discovery_feature(values[discovery, column, :], y_image[discovery])["aurocs"]
        np.testing.assert_array_equal(aurocs, stored[column])


def test_discovery_selection_reproduces_the_frozen_feature(root: Path, pooled: Path, work: Path) -> None:
    frozen = json.loads((root / "discovery_selection.json").read_text(encoding="utf-8"))
    stored = {int(row["K"]): row for row in _rows(root / "k_sensitivity" / "discovery_choices.csv")}
    config = load_config(CONFIG)
    selections = {}
    for k in (config["pooling"]["reporting_k"], config["pooling"]["original_k"]):
        output = work / f"discovery_selection_k{k}.json"
        arguments = ["--labels", root / "annotations.csv", "--scores", pooled, "--k", str(k), "--output", output]
        _dscope("readout", "select-discovery", *_run_inputs(root), *arguments)
        selections[k] = json.loads(output.read_text(encoding="utf-8"))

    for k, selection in selections.items():
        assert selection["unit_id"] == frozen["unit_id"] == config["sae"]["unit_id"]
        assert (selection["aggregation_k"], selection["selected_feature_id"]) == (k, FEATURE)
        assert (selection["n_discovery_resolved"], selection["n_discovery_uncertain"]) == (77, 3)
        assert selection["discovery_tie_count"] == int(stored[k]["discovery_tie_count"]) == 1
        assert selection["discovery_auroc"] == float(stored[k]["selected_discovery_auroc"])
    # The frozen K = 103 record of the original run stores its discovery AUROC in float32.
    original = selections[config["pooling"]["original_k"]]
    assert frozen["selected_feature_id"] == FEATURE
    assert np.float32(original["discovery_auroc"]) == np.float32(frozen["discovery_auroc"])
    assert (frozen["n_discovery_resolved"], frozen["n_discovery_uncertain"]) == (77, 3)


def test_held_out_readout_at_k16_matches_the_stored_results_and_the_paper(root: Path, pooled: Path, work: Path) -> None:
    output = work / "results.json"
    _dscope(
        "readout",
        "evaluate",
        *_run_inputs(root),
        "--labels",
        root / "annotations.csv",
        "--scores",
        pooled,
        "--text-selection",
        root / "text_selection.json",
        "--discovery-selection",
        root / "discovery_selection.json",
        "--image-scores",
        root / "image_scores.csv",
        "--output",
        output,
    )
    ours = json.loads(output.read_text(encoding="utf-8"))
    stored = json.loads((root / "paper_k16" / "results_k16.json").read_text(encoding="utf-8"))

    assert ours["aggregation_k"] == stored["aggregation_k"] == 16
    for population in ("paired_test_y_prompt", "all_test_y_image"):
        assert ours[population] == stored[population]
    image = ours["all_test_y_image"]
    assert (image["n_resolved"], image["n_positive"], image["n_negative"], image["n_uncertain"]) == (118, 35, 83, 2)
    assert (image["bootstrap_resamples"], image["bootstrap_valid"], image["n_scene_clusters"]) == (1000, 1000, 40)
    assert round(image["methods"]["B_discovery_selected_feature"]["auroc"], 3) == PAPER_TEST_AUROC


def test_k_sensitivity_tables_match_the_stored_sweep_and_the_paper(root: Path, pooled: Path, work: Path) -> None:
    output = work / "k_sensitivity"
    arguments = ["--labels", root / "annotations.csv", "--scores", pooled, "--output", output]
    _dscope(
        "readout",
        "k-sensitivity",
        *_run_inputs(root),
        "--discovery-selection",
        root / "discovery_selection.json",
        *arguments,
    )
    stored_names = {
        "discovery_choices": "discovery_choices",
        "summary": "summary",
        "fixed_delta_vs_reference": "fixed_delta_vs_k103",
    }
    for name, stored_name in stored_names.items():
        assert _rows(output / f"{name}.csv") == _rows(root / "k_sensitivity" / f"{stored_name}.csv"), name

    # The original run subtracted the float32 pooled scores in float32; the readout casts them to
    # float64 first, which is exact, so rounding its differences to float32 gives the stored values.
    differences = ("fixed_positive_minus_negative", "selected_positive_minus_negative")
    pairs = _rows(output / "same_prompt_pairs.csv")
    stored_pairs = _rows(root / "k_sensitivity" / "same_prompt_pairs.csv")
    # Two held-out same-prompt pairs with opposite human labels, at each of the ten K.
    assert len(pairs) == len(stored_pairs) == 2 * len(load_config(CONFIG)["pooling"]["k_grid"])
    for ours, theirs in zip(pairs, stored_pairs, strict=True):
        assert {key: value for key, value in ours.items() if key not in differences} == {
            key: value for key, value in theirs.items() if key not in differences
        }
        for key in differences:
            assert np.float32(float(ours[key])) == np.float32(float(theirs[key])), key

    summary = {int(row["K"]): row for row in _rows(output / "summary.csv")}
    sweep = _rows(root / "paper_k16" / "readout_k_sweep.csv")
    assert [int(row["K"]) for row in sweep] == list(PAPER_K_SWEEP)
    assert [summary[int(row["K"])] for row in sweep] == sweep
    assert {k: int(summary[k]["selected_feature_id"]) for k in PAPER_K_SWEEP} == dict.fromkeys(PAPER_K_SWEEP, FEATURE)
    assert {k: round(float(summary[k]["selected_test_image_auroc"]), 3) for k in PAPER_K_SWEEP} == PAPER_K_SWEEP
