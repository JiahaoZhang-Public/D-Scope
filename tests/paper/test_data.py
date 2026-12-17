"""``paper/data/`` stays small, documented and free of per-sample or identifying data."""

from __future__ import annotations

import ast
import csv
import hashlib
import re
from pathlib import Path

import pytest

from paper import datasets

DATA = datasets.DATA_DIR
README = DATA / "README.md"
CHECKSUMS = DATA / "SHA256SUMS"
PAPER = DATA.parent
LIMIT_BYTES = 5 * 1024 * 1024
FORBIDDEN_COLUMNS = {"wandb_url", "hf_repo", "hf_bytes", "source_run_id", "mismatched_source_run_id"}
LABEL_COLUMNS = {"y_image", "y_prompt", "label", "human_label", "image_id"}
CHECKSUM_LINE = re.compile(r"(?P<digest>[0-9a-f]{64})  (?P<name>\S+)")


def _data_files() -> list[Path]:
    return sorted(
        path
        for path in DATA.iterdir()
        if path.is_file() and path.name not in {README.name, CHECKSUMS.name} and not path.name.startswith(".")
    )


def _recorded_checksums() -> list[tuple[str, str]]:
    """``(name, digest)`` of every line of ``SHA256SUMS`` (``sha256sum`` format), in file order."""
    entries = []
    for line in CHECKSUMS.read_text(encoding="utf-8").splitlines():
        match = CHECKSUM_LINE.fullmatch(line)
        assert match, f"malformed line in paper/data/SHA256SUMS: {line!r}"
        entries.append((match["name"], match["digest"]))
    return entries


def test_total_size_is_within_the_limit() -> None:
    assert sum(path.stat().st_size for path in DATA.rglob("*") if path.is_file()) <= LIMIT_BYTES


def test_tables_are_stored_without_line_ending_conversion() -> None:
    assert (DATA / ".gitattributes").read_text(encoding="utf-8").splitlines()[-1] == "* -text"


def test_only_tables_are_distributed() -> None:
    assert {path.suffix for path in _data_files()} <= {".csv", ".json"}
    assert not [path for path in DATA.rglob("*") if path.is_dir()]


@pytest.mark.parametrize("path", _data_files(), ids=lambda path: path.name)
def test_file_is_documented(path: Path) -> None:
    rows = [line for line in README.read_text(encoding="utf-8").splitlines() if line.startswith(f"| `{path.name}`")]
    assert len(rows) == 1, f"{path.name} needs one row in paper/data/README.md"


@pytest.mark.parametrize("path", _data_files(), ids=lambda path: path.name)
def test_file_checksum_is_recorded(path: Path) -> None:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    recorded = [entry for name, entry in _recorded_checksums() if name == path.name]
    assert len(recorded) == 1, f"{path.name} needs one entry in paper/data/SHA256SUMS"
    assert recorded[0] == digest, f"checksum of {path.name} changed; update paper/data/SHA256SUMS"


def test_checksums_list_exactly_the_data_files_in_order() -> None:
    assert [name for name, _ in _recorded_checksums()] == [path.name for path in _data_files()]


@pytest.mark.parametrize("path", [p for p in _data_files() if p.suffix == ".csv"], ids=lambda path: path.name)
def test_no_identifying_or_label_columns(path: Path) -> None:
    with path.open(newline="", encoding="utf-8") as handle:
        header = set(next(csv.reader(handle)))
    assert not header & (FORBIDDEN_COLUMNS | LABEL_COLUMNS)


def test_readout_data_holds_only_printed_aggregates() -> None:
    aggregates = datasets.readout_aggregates()
    assert set(aggregates) == {"description", "annotation_counts", "pooling_sensitivity"}
    for entry in aggregates["pooling_sensitivity"]:
        assert re.fullmatch(r"0\.\d{3}", entry["test_auroc"])


def test_only_the_dataset_module_reads_files() -> None:
    readers = {"open", "read_text", "read_bytes", "reader", "DictReader", "loads", "load"}
    offenders = []
    for path in sorted(PAPER.rglob("*.py")):
        if path.name == "datasets.py":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                name = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")
                if name in readers:
                    offenders.append(f"{path.relative_to(PAPER)}:{node.lineno} {name}")
    assert offenders == []


def test_loaders_see_the_expected_populations() -> None:
    assert len(datasets.steering_seeds()) == 5346
    assert len(datasets.dictionary_units()) == 150
    assert len(datasets.visual_index_sizes()) == 30
    assert len(datasets.style_units()) == 30
    assert len(datasets.style_targets()) == 300
    assert set(datasets.style_evaluators()) == {"sana", "nitro"}
    assert len(datasets.style_class_accuracy()) == 102
