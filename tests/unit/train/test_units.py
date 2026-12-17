"""The unit matrix, the formal-unit builder, the committed units file and the job expansion."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from dscope.config import load_config
from dscope.train.config import resolve_multi_sae_plan
from dscope.train.units import (
    FORMAL_UNIT_COUNT,
    LAYERS,
    MODELS,
    NORMALIZATIONS,
    TUNED_SAE_TYPES,
    build_formal_units,
    expand_protocol,
    full_unit_id,
    load_formal_units,
    matrix_unit_ids,
    selection_from_row,
    selections_from_units_file,
    tuning_unit_id,
    write_expanded_protocol,
)

DICTIONARIES = Path(__file__).resolve().parents[3] / "configs" / "paper" / "dictionaries"
UNITS = DICTIONARIES / "units.yaml"
PROTOCOL = DICTIONARIES / "protocol.yaml"


def _selections(**overrides: Any) -> list[dict[str, Any]]:
    return [
        {
            "model": model,
            "layer": layer,
            "normalization": normalization_id,
            "sae_type": sae_type,
            "status": "selected",
            "selected_coefficient": 1e-5,
            "selected_initial_l0": 512 if sae_type == "jumprelu" else None,
            "validation_mean_l0": 80.0,
            "validation_mse": 0.1,
            **overrides,
        }
        for model in MODELS
        for layer in LAYERS
        for normalization_id, _ in NORMALIZATIONS
        for sae_type in TUNED_SAE_TYPES
    ]


def test_unit_id_formats_are_stable() -> None:
    assert full_unit_id("sana_sprint_0.6b", 14, "mean_center_mean", "vanilla_l1") == (
        "sana_sprint_0.6b__layer_14__mean_center_mean__vanilla_l1"
    )
    assert full_unit_id("nitro_1_pixart_0.6b", 2, "rms", "topk") == "nitro_1_pixart_0.6b__layer_02__rms__topk"
    assert tuning_unit_id("sana_sprint_0.6b", 8, "none", "jumprelu", 4) == (
        "sana_sprint_0.6b__layer_08__none__jumprelu__coef_04"
    )
    ids = matrix_unit_ids()
    assert len(ids) == len(set(ids)) == FORMAL_UNIT_COUNT == 150
    assert ids[:3] == [
        "sana_sprint_0.6b__layer_02__none__vanilla_l1",
        "sana_sprint_0.6b__layer_02__none__topk",
        "sana_sprint_0.6b__layer_02__none__jumprelu",
    ]


def test_full_matrix_contains_150_units_after_all_cells_match() -> None:
    units = build_formal_units(_selections())

    assert len(units) == 150
    assert [unit["id"] for unit in units] == matrix_unit_ids()
    assert {unit["sae"]["type"] for unit in units} == {"vanilla_l1", "topk", "jumprelu"}
    assert {unit["activation"]["hook"] for unit in units} == {"block_output"}
    assert {unit["training"]["steps"] for unit in units} == {100_000}
    topk = [unit for unit in units if unit["sae"]["type"] == "topk"]
    assert len(topk) == 50
    assert all(unit["sae"]["top_k"] == 64 and unit["sae"]["auxk_coef"] == 1 / 32 for unit in topk)
    assert all(unit["sae"]["sparsity_coefficient"] == 0.0 for unit in topk)
    assert all(unit["sae"]["jumprelu_initial_l0"] == 512 for unit in units if unit["sae"]["type"] == "jumprelu")


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"status": "sparsity_unmatched", "selected_coefficient": None}, "requires a selected cell"),
        ({"selected_coefficient": 0.0}, "must be positive"),
        ({"validation_mean_l0": 100.5}, "outside the registered target"),
        ({"validation_mean_l0": 63.9}, "outside the registered target"),
        ({"selected_initial_l0": None}, "positive initial L0"),
    ],
)
def test_formal_builder_rejects_invalid_selections(changes: dict[str, Any], message: str) -> None:
    selections = _selections()
    jump = next(index for index, row in enumerate(selections) if row["sae_type"] == "jumprelu")
    selections[jump] = {**selections[jump], **changes}

    with pytest.raises(ValueError, match=message):
        build_formal_units(selections)


def test_formal_builder_requires_every_cell_exactly_once() -> None:
    selections = _selections()

    with pytest.raises(ValueError, match="missing"):
        build_formal_units(selections[1:])
    with pytest.raises(ValueError, match="duplicate"):
        build_formal_units([*selections, selections[0]])
    vanilla = next(row for row in selections if row["sae_type"] == "vanilla_l1")
    vanilla["selected_initial_l0"] = 100
    with pytest.raises(ValueError, match="cannot set an initial L0"):
        build_formal_units(selections)


def test_selection_rows_from_a_csv_table_are_normalized() -> None:
    row = {
        "model": "nitro_1_pixart_0.6b",
        "layer": "2",
        "normalization": "rms",
        "sae_type": "vanilla_l1",
        "status": "selected",
        "candidate_count": "5",
        "selected_unit_id": "nitro_1_pixart_0.6b__layer_02__rms__vanilla_l1__coef_03",
        "selected_coefficient": "0.03",
        "selected_initial_l0": "",
        "validation_mean_l0": "87.2",
        "validation_mse": "10.6",
    }

    assert selection_from_row(row) == {
        "model": "nitro_1_pixart_0.6b",
        "layer": 2,
        "normalization": "rms",
        "sae_type": "vanilla_l1",
        "status": "selected",
        "selected_coefficient": 0.03,
        "selected_initial_l0": None,
        "validation_mean_l0": 87.2,
        "validation_mse": 10.6,
        "candidate_count": 5,
        "selected_unit_id": "nitro_1_pixart_0.6b__layer_02__rms__vanilla_l1__coef_03",
    }


def test_units_file_lists_the_150_units_in_matrix_order() -> None:
    payload = load_config(UNITS)
    entries = payload["units"]

    assert [entry["id"] for entry in entries] == matrix_unit_ids()
    assert payload["target_validation_mean_l0"] == [64.0, 100.0]
    tuned = [entry for entry in entries if not entry["id"].endswith("__topk")]
    assert len(tuned) == 100
    for entry in tuned:
        assert isinstance(entry["sparsity_coefficient"], float) and entry["sparsity_coefficient"] > 0
        assert 64.0 <= entry["validation_mean_l0"] <= 100.0
        assert entry["selected_trial"].startswith(f"{entry['id']}__")
        assert entry["candidate_count"] >= 5
        assert ("jumprelu_initial_l0" in entry) == entry["id"].endswith("__jumprelu")
    assert all(set(entry) == {"id"} for entry in entries if entry["id"].endswith("__topk"))


def test_verified_layer14_selections_build_30_formal_units() -> None:
    selections = [row for row in selections_from_units_file(load_config(UNITS)) if row["layer"] == 14]

    units = build_formal_units(selections, layers=(14,))
    sana_units = build_formal_units(selections, model="sana_sprint_0.6b", layers=(14,))
    nitro_units = build_formal_units(selections, model="nitro_1_pixart_0.6b", layers=(14,))

    assert len(selections) == 20
    assert len(units) == 30
    assert len(sana_units) == len(nitro_units) == 15
    assert {unit["activation"]["layer"] for unit in units} == {14}
    assert sum(unit["sae"]["type"] == "topk" for unit in units) == 10
    by_id = {unit["id"]: unit for unit in units}
    sana_none_jump = by_id["sana_sprint_0.6b__layer_14__none__jumprelu"]
    assert sana_none_jump["sae"]["sparsity_coefficient"] == 1e-4
    assert sana_none_jump["sae"]["jumprelu_initial_l0"] == 3896
    nitro_layernorm_vanilla = by_id["nitro_1_pixart_0.6b__layer_14__layernorm_sqrt_d__vanilla_l1"]
    assert nitro_layernorm_vanilla["sae"]["sparsity_coefficient"] == 0.05979567791199593


def test_units_file_rejects_malformed_entries() -> None:
    payload = load_config(UNITS)

    reordered = copy.deepcopy(payload)
    reordered["units"][0], reordered["units"][1] = reordered["units"][1], reordered["units"][0]
    with pytest.raises(ValueError, match="matrix order"):
        selections_from_units_file(reordered)
    topk_with_value = copy.deepcopy(payload)
    topk_with_value["units"][1]["sparsity_coefficient"] = 0.1
    with pytest.raises(ValueError, match="TopK entry"):
        selections_from_units_file(topk_with_value)
    unknown = copy.deepcopy(payload)
    unknown["units"][0]["lr"] = 1e-3
    with pytest.raises(ValueError, match="unknown keys"):
        selections_from_units_file(unknown)
    with pytest.raises(ValueError, match="schema_version"):
        selections_from_units_file({**payload, "schema_version": "other"})


def test_protocol_expands_to_the_four_trained_jobs() -> None:
    expanded = expand_protocol(PROTOCOL)

    assert {job: len(config["sae_units"]) for job, config in expanded.jobs.items()} == {
        "sana_sprint_0.6b__layer_14": 15,
        "nitro_1_pixart_0.6b__layer_14": 15,
        "sana_sprint_0.6b__layers_02_08_20_26": 60,
        "nitro_1_pixart_0.6b__layers_02_08_20_26": 60,
    }
    assert expanded.manifest["unit_ids"] == matrix_unit_ids()
    assert (
        expanded.manifest["units_sha256"] == expanded.jobs["sana_sprint_0.6b__layer_14"]["provenance"]["units_sha256"]
    )
    sana = expanded.jobs["sana_sprint_0.6b__layers_02_08_20_26"]
    nitro = expanded.jobs["nitro_1_pixart_0.6b__layer_14"]
    assert sana["activation_pipeline"] == {
        "buffer_tokens": 262_144,
        "storage_dtype": "bf16",
        "max_buffer_bytes": 4_294_967_296,
        "shuffle": True,
        "seed": 0,
        "unit_schedule": "sequential",
        "normalization_calibration_tokens": 65_536,
        "normalization_scope": "per_unit",
        "prompt_batch_size": 32,
    }
    assert nitro["activation_pipeline"]["prompt_batch_size"] == 12
    assert sana["data"] == {
        "prompt_path": "data/laion_coco_prompts_500k.jsonl",
        "validation_fraction": 0.025,
        "evaluation_fraction": 0.025,
        "seed": 0,
    }
    assert nitro["model"]["type"] == "nitro_pixart"
    assert nitro["inference"]["timesteps"] == [400]
    assert sana["wandb"]["enabled"] is False
    assert not {"entity", "id"} & set(sana["wandb"])
    for config in expanded.jobs.values():
        plan = resolve_multi_sae_plan(config)
        assert plan.steps == 100_000
        assert plan.pipeline.normalization_scope == "per_unit"
        assert {request.layer for request in plan.activation_requests} == set(config["experiment"]["layers"])


def test_expansion_overrides_prompt_path_and_output_root() -> None:
    expanded = expand_protocol(PROTOCOL, prompt_path="/data/prompts.jsonl", output_root="out")

    job = expanded.jobs["nitro_1_pixart_0.6b__layer_14"]
    assert job["data"]["prompt_path"] == "/data/prompts.jsonl"
    assert job["runtime"]["output_dir"] == "out/nitro_1_pixart_0.6b__layer_14"


def _edited_protocol(directory: Path, jobs: list[dict[str, Any]]) -> Path:
    protocol = load_config(PROTOCOL)
    protocol["training_jobs"]["jobs"] = jobs
    directory.mkdir()
    (directory / "units.yaml").write_bytes(UNITS.read_bytes())
    path = directory / "protocol.yaml"
    path.write_text(yaml.safe_dump(protocol, sort_keys=False), encoding="utf-8")
    return path


def test_expansion_requires_every_unit_in_exactly_one_job(tmp_path: Path) -> None:
    jobs = load_config(PROTOCOL)["training_jobs"]["jobs"]
    overlapping = [{**jobs[0], "layers": [14, 2]}, *jobs[1:]]

    with pytest.raises(ValueError, match="not covered"):
        expand_protocol(_edited_protocol(tmp_path / "missing", jobs[:-1]))
    with pytest.raises(ValueError, match="is in jobs"):
        expand_protocol(_edited_protocol(tmp_path / "overlap", overlapping))
    with pytest.raises(ValueError, match="duplicate training job"):
        expand_protocol(_edited_protocol(tmp_path / "duplicate", [*jobs, jobs[0]]))


def test_expanded_jobs_are_written_and_reload(tmp_path: Path) -> None:
    expanded = expand_protocol(PROTOCOL)
    out = tmp_path / "jobs"

    written = write_expanded_protocol(expanded, out)

    assert sorted(path.name for path in written) == sorted([*(f"{job}.yaml" for job in expanded.jobs), "manifest.json"])
    reloaded = load_config(out / "sana_sprint_0.6b__layer_14.yaml")
    assert reloaded == expanded.jobs["sana_sprint_0.6b__layer_14"]
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["unit_count"] == 150
    with pytest.raises(FileExistsError):
        write_expanded_protocol(expanded, out)


def test_load_formal_units_matches_the_generic_builder() -> None:
    units = load_formal_units(UNITS)

    assert units == build_formal_units(selections_from_units_file(load_config(UNITS)))
    assert sum(unit["model"] == "sana_sprint_0.6b" for unit in units) == 75
