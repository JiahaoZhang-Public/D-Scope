"""Benchmark populations, fixed batches and run-directory I/O (``dscope.bench.cases``, ``dscope.bench.io``)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from dscope.bench.cases import CaseSeed, case_seed_rows, cases_for_phase, filter_case_ids, fixed_batches
from dscope.bench.data import load_benchmark
from dscope.bench.io import (
    ParallelImageWriter,
    adapter_images,
    append_jsonl,
    existing_batch_outputs,
    valid_png,
    write_csv,
    write_manifest,
)
from dscope.models.environment import ModelEnvironment


def _environment(**overrides: object) -> ModelEnvironment:
    values: dict[str, object] = {
        "environment_id": "fake",
        "family": "sana",
        "adapter_name": "fake",
        "model_config": {"checkpoint": "fake/model", "revision": "r" * 40},
        "inference": {"num_inference_steps": 2, "guidance_scale": 4.5},
        "fixed_batch_size": 4,
        "token_grid": (2, 2),
    }
    values.update(overrides)
    return ModelEnvironment(**values)  # type: ignore[arg-type]


def test_registered_phase_partition_is_disjoint_and_complete() -> None:
    cases = load_benchmark()

    dev = cases_for_phase(cases, "development", frontier_contexts_per_target=2)
    frontier = cases_for_phase(cases, "frontier", frontier_contexts_per_target=2)
    test = cases_for_phase(cases, "test", frontier_contexts_per_target=2)

    assert (len(dev), len(frontier), len(test)) == (200, 160, 640)
    assert len({case.case_id for case in (*dev, *frontier, *test)}) == 1_000
    assert cases_for_phase(cases, "all", frontier_contexts_per_target=0) == cases
    assert len(cases_for_phase(cases, "test", frontier_contexts_per_target=0)) == 800
    with pytest.raises(ValueError, match="unsupported benchmark phase"):
        cases_for_phase(cases, "holdout", frontier_contexts_per_target=0)  # type: ignore[arg-type]


def test_rows_are_case_major_then_seed(kit: SimpleNamespace) -> None:
    cases = [kit.case("color-001-ctx01"), kit.case("color-001-ctx02")]
    rows = case_seed_rows(cases, [0, 1])
    assert [(row.case.case_id, row.seed) for row in rows] == [
        ("color-001-ctx01", 0),
        ("color-001-ctx01", 1),
        ("color-001-ctx02", 0),
        ("color-001-ctx02", 1),
    ]


def test_fixed_batches_mark_tail_duplicates_as_padding(kit: SimpleNamespace) -> None:
    rows = [CaseSeed(kit.case(f"color-001-ctx0{index + 1}"), index) for index in range(3)]

    batches = list(fixed_batches(rows, 2))

    assert len(batches) == 2
    assert batches[-1][0].padding is False
    assert batches[-1][1].padding is True
    assert batches[-1][1].case == batches[-1][0].case and batches[-1][1].seed == batches[-1][0].seed
    with pytest.raises(ValueError, match="positive"):
        list(fixed_batches(rows, 0))


def test_filter_case_ids_keeps_benchmark_order_and_rejects_unknown_ids(kit: SimpleNamespace) -> None:
    cases = [kit.case(f"color-001-ctx0{index}") for index in range(1, 4)]
    assert filter_case_ids(cases, None) is cases
    assert [case.case_id for case in filter_case_ids(cases, ["color-001-ctx03", "color-001-ctx01"])] == [
        "color-001-ctx01",
        "color-001-ctx03",
    ]
    with pytest.raises(ValueError, match="unknown benchmark case IDs"):
        filter_case_ids(cases, ["missing"])


def test_parallel_image_writer_flushes_valid_lossless_pngs(tmp_path: Path) -> None:
    paths = [tmp_path / f"image-{index}.png" for index in range(5)]
    with ParallelImageWriter(workers=2, compress_level=0, max_pending=2) as writer:
        for index, path in enumerate(paths):
            writer.submit(Image.new("RGB", (8, 8), (index, 0, 0)), path)
        writer.flush()
        assert all(valid_png(path) for path in paths)

    assert all(valid_png(path) for path in paths)
    assert [Image.open(path).getpixel((0, 0)) for path in paths] == [(index, 0, 0) for index in range(5)]
    with pytest.raises(ValueError, match="workers"):
        ParallelImageWriter(workers=0)
    with pytest.raises(ValueError, match="compression"):
        ParallelImageWriter(compress_level=10)


def test_existing_batch_outputs_support_resume_without_counting_padding(tmp_path: Path, kit: SimpleNamespace) -> None:
    case = kit.case()
    batch = (CaseSeed(case, 0), CaseSeed(case, 0, padding=True))
    condition = "method"
    assert existing_batch_outputs(tmp_path, condition, batch) == (0, 1)
    output = tmp_path / "conditions" / condition / case.case_id / "seed0" / "steered.png"
    output.parent.mkdir(parents=True)
    Image.new("RGB", (8, 8), "red").save(output)
    assert existing_batch_outputs(tmp_path, condition, batch) == (1, 1)
    output.write_bytes(output.read_bytes()[:-8])
    assert valid_png(output) is False
    assert existing_batch_outputs(tmp_path, condition, batch) == (0, 1)
    assert not output.exists()


def test_append_jsonl_deduplicates_case_seed_rows(tmp_path: Path) -> None:
    path = tmp_path / "generation.jsonl"
    append_jsonl(path, [{"case_id": "case", "seed": 0, "value": 1}])
    append_jsonl(
        path,
        [
            {"case_id": "case", "seed": 0, "value": 1},
            {"case_id": "case", "seed": 1, "value": 2},
        ],
    )
    assert len(path.read_text().splitlines()) == 2
    append_jsonl(path, [])
    assert len(path.read_text().splitlines()) == 2


def test_write_manifest_merges_conditions_and_references(tmp_path: Path) -> None:
    environment = _environment()
    write_manifest(tmp_path, environment, ["a"])
    write_manifest(tmp_path, environment, ["b"], references_root="/refs")
    body = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert body["conditions"] == {"a": {}, "b": {}}
    assert body["references_root"] == "/refs"
    assert body["name"] == "fake"
    assert body["generator"] == "fake/model"
    assert body["fixed_batch_size"] == 4
    assert body["inference_steps"] == 2
    assert body["guidance_scale"] == 4.5
    assert (tmp_path / "manifest.json").read_text(encoding="utf-8").endswith("}\n")


def test_adapter_images_checks_the_count() -> None:
    images = [Image.new("RGB", (2, 2))]
    assert adapter_images(SimpleNamespace(value=images), 1) is images
    with pytest.raises(TypeError, match="2 images"):
        adapter_images(SimpleNamespace(value=images), 2)


def test_write_csv_uses_the_first_row_as_header(tmp_path: Path) -> None:
    write_csv(tmp_path / "out" / "table.csv", [{"a": 1, "b": 0.5}, {"a": 2, "b": None}])
    assert (tmp_path / "out" / "table.csv").read_bytes() == b"a,b\r\n1,0.5\r\n2,\r\n"
