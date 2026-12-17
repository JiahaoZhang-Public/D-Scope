"""Retrieval over the released feature indexes selects the features recorded by the paper run.

Reads ``$DSCOPE_REPRO_DATA/catalogs/D-Scope-Codebook-SANA-Sprint/units/<unit>/``
(two released indexes) and the paper run's
``steering_benchmark_run/seeds/seed-0/data/sana-student/metrics.parquet``
(``e303_run/`` in older staging layouts). The SigLIP 2 text
embeddings of the eight benchmark cases are the recorded outputs of the golden
case ``models_text/siglip2_queries`` (revision-locked SigLIP 2 on GPU), so the
test needs no text model: it builds the direct and contrastive queries with
``dscope.retrieval.query`` and matches them with ``dscope.retrieval.match``.
It also checks the SHA-256 pins of ``configs/paper/steering_benchmark/units.yaml``
against the run's recorded input assets and the staged files.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from safetensors.torch import load_file

from dscope.bench.data import load_benchmark
from dscope.hub.digest import sha256_file
from dscope.index.index import FeatureIndex
from dscope.models.environment import load_yaml_mapping
from dscope.retrieval.match import retrieve_embedding
from dscope.retrieval.query import feature_query, feature_query_embeddings

pytestmark = pytest.mark.repro

ROOT = Path(__file__).resolve().parents[2]
TEXT_EMBEDDINGS = ROOT / "tests" / "golden" / "fixtures" / "models_text" / "siglip2_queries" / "outputs.safetensors"
UNITS = (
    "sana_sprint_0.6b__layer_14__mean_center_mean__vanilla_l1",
    "sana_sprint_0.6b__layer_14__mean_center_geometric_median__jumprelu",
)
CASE_IDS = tuple(f"color-00{target}-ctx{context}" for target in (1, 2, 3, 4) for context in ("01", "06"))


@pytest.fixture(scope="module")
def recorded(steering_benchmark_run_dir: Path) -> list[dict[str, Any]]:
    pq = pytest.importorskip("pyarrow.parquet")
    path = steering_benchmark_run_dir / "seeds" / "seed-0" / "data" / "sana-student" / "metrics.parquet"
    columns = ["condition", "case_id", "feature_id", "retrieval_score", "retrieval_query", "feature_index_sha256"]
    rows: list[dict[str, Any]] = pq.read_table(path, columns=columns).to_pylist()
    return [row for row in rows if row["case_id"] in CASE_IDS and row["feature_id"] is not None]


@pytest.mark.parametrize("strategy", ["direct", "contrastive"])
@pytest.mark.parametrize("unit_id", UNITS)
def test_retrieval_selects_the_recorded_features(
    repro_data_dir: Path, recorded: list[dict[str, Any]], unit_id: str, strategy: str
) -> None:
    units = {
        unit["unit_id"]: unit
        for unit in load_yaml_mapping(ROOT / "configs/paper/steering_benchmark/units.yaml")["units"]
    }
    manifest = repro_data_dir / "catalogs" / "D-Scope-Codebook-SANA-Sprint" / "units" / unit_id / "manifest.json"
    index = FeatureIndex.load(
        manifest,
        expected_unit_id=unit_id,
        expected_checkpoint_sha256=units[unit_id]["checkpoint_sha256"],
        expected_manifest_sha256=units[unit_id]["feature_index_sha256"],
    )
    text = load_file(TEXT_EMBEDDINGS)
    by_id = {case.case_id: case for case in load_benchmark()}
    cases = [by_id[case_id] for case_id in CASE_IDS]
    embeddings = feature_query_embeddings(cases, strategy, lambda value: text[f"text/{value}"])
    prefix = f"sae__{unit_id}__{strategy}__rho"
    for case in cases:
        query = feature_query(case, strategy)
        match = retrieve_embedding(index, query, embeddings[query])
        rows = [row for row in recorded if row["case_id"] == case.case_id and row["condition"].startswith(prefix)]
        assert len(rows) == 10, (case.case_id, strategy)  # one row per strength of the grid
        assert {row["feature_id"] for row in rows} == {match.feature_id}, (case.case_id, strategy)
        assert {row["retrieval_query"] for row in rows} == {query}
        assert {row["feature_index_sha256"] for row in rows} == {index.manifest_sha256}
        for row in rows:
            assert row["retrieval_score"] == pytest.approx(match.score, abs=1e-5)


def test_units_file_matches_the_recorded_input_assets(repro_data_dir: Path, steering_benchmark_run_dir: Path) -> None:
    assets = json.loads((steering_benchmark_run_dir / "protocol" / "input-assets.json").read_text(encoding="utf-8"))
    units = load_yaml_mapping(ROOT / "configs/paper/steering_benchmark/units.yaml")
    recorded = {unit["unit_id"]: unit for unit in assets["units"]}
    assert {unit["unit_id"] for unit in units["units"]} == set(recorded)
    for unit in units["units"]:
        source = recorded[unit["unit_id"]]
        assert unit["family"] == source["family"]
        assert unit["checkpoint_sha256"] == source["checkpoint_sha256"]
        assert unit["feature_index_sha256"] == source["feature_index_sha256"]
    for family, repositories in assets["repositories"].items():
        entry = units["families"][family]
        assert entry["checkpoint_revision"] == repositories["model_revision"]
        assert entry["feature_catalog_revision"] == repositories["catalog_revision"]


def test_staged_checkpoints_and_indexes_match_their_pins(repro_data_dir: Path) -> None:
    units = {
        unit["unit_id"]: unit
        for unit in load_yaml_mapping(ROOT / "configs/paper/steering_benchmark/units.yaml")["units"]
    }
    checked = 0
    for path in sorted((repro_data_dir / "checkpoints").glob("*/units/*/best.pt")):
        assert sha256_file(path) == units[path.parent.name]["checkpoint_sha256"]
        checked += 1
    for path in sorted((repro_data_dir / "catalogs").glob("*/units/*/manifest.json")):
        assert sha256_file(path) == units[path.parent.name]["feature_index_sha256"]
        checked += 1
    assert checked >= len(UNITS)
