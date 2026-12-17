"""The paper's dictionary evaluation used the sampling, coherence and coverage settings of the shipped configs.

Reads the archived evaluation of the 150 dictionaries (App. B.2; Tabs. 4-5,
Fig. 3) from ``$DSCOPE_REPRO_DATA/dictionary_evaluation/``:
``configs/resolved_config.yaml`` and ``metrics/{sana,nitro}_unit_metrics.jsonl``.
Every unit was scored on the 184 features that
``configs/paper/dictionaries/evaluation_{sana,nitro}.yaml`` sample for it, and
its coverage is ``|E| / 184`` over those features, not over the dictionary.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from dscope.config import load_config
from dscope.evaluate.report import deterministic_feature_sample
from dscope.train.units import load_formal_units

pytestmark = pytest.mark.repro

ROOT = Path(__file__).resolve().parents[2]
DICTIONARIES = ROOT / "configs" / "paper" / "dictionaries"
MODELS = {"sana": "sana_sprint_0.6b", "nitro": "nitro_1_pixart_0.6b"}


def _rows(directory: Path, model: str) -> list[dict[str, Any]]:
    text = (directory / "metrics" / f"{model}_unit_metrics.jsonl").read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


@pytest.mark.parametrize("model", sorted(MODELS))
def test_every_unit_was_scored_on_the_features_the_shipped_config_samples(
    dictionary_evaluation_dir: Path, model: str
) -> None:
    config = load_config(DICTIONARIES / f"evaluation_{model}.yaml")
    protocol = config["post_training_evaluation"]
    encoders = {encoder["name"] for encoder in config["semantic_coherence"]["encoders"]}
    rows = _rows(dictionary_evaluation_dir, model)
    expected_ids = [str(unit["id"]) for unit in load_formal_units(DICTIONARIES / "units.yaml")]

    assert sorted(row["unit_id"] for row in rows) == sorted(
        uid for uid in expected_ids if uid.startswith(MODELS[model])
    )
    for row in rows:
        sampled = deterministic_feature_sample(
            row["unit_id"],
            feature_count=int(row["feature_count"]),
            sample_count=int(protocol["semantic_feature_sample_count"]),
            seed=int(protocol["semantic_feature_sample_seed"]),
        )
        assert row["semantic_sample_feature_ids"] == list(sampled), row["unit_id"]
        assert row["semantic_sample_count"] == 184
        assert set(row["semantic_coherence"]) == encoders
        for summary in row["semantic_coherence"].values():
            assert summary["feature_count"] == 184
            assert summary["eligibility_coverage"] == summary["eligible_feature_count"] / 184


def test_recorded_evaluation_settings_equal_the_shipped_configs(dictionary_evaluation_dir: Path) -> None:
    resolved = yaml.safe_load((dictionary_evaluation_dir / "configs" / "resolved_config.yaml").read_text())
    evaluation = resolved["evaluation"]
    protocol = load_config(DICTIONARIES / "protocol.yaml")["prompt_dataset"]
    for model in MODELS:
        config = load_config(DICTIONARIES / f"evaluation_{model}.yaml")
        runs = config["runs"]
        assert (
            evaluation["sampled_features_per_sae"]
            == config["post_training_evaluation"]["semantic_feature_sample_count"]
        )
        assert evaluation["image_count_per_model"] == config["post_training_evaluation"]["image_count"]
        assert evaluation["checkpoint_role"] == config["post_training_evaluation"]["checkpoint_role"]
        assert evaluation["top_unique_images"] == config["semantic_coherence"]["top_units"]
        assert evaluation["crop_scale_in_token_cells"] == config["semantic_coherence"]["crop"]["scale_in_token_cells"]
        assert resolved["visual_encoders"] == {
            encoder["name"]: encoder["revision"] for encoder in config["semantic_coherence"]["encoders"]
        }
        assert evaluation["prompt_ids_sha256"] == runs[1]["merge_contract"]["expected_prompt_ids_sha256"]
    assert evaluation["prompt_sha256"] == protocol["materialized_sha256"]
