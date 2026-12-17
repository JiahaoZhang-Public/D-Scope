"""The committed golden fixtures are complete and the comparator accepts them against themselves."""

from __future__ import annotations

from pathlib import Path

import pytest
from golden_support import GoldenStore, sha256


def test_every_listed_file_matches_its_checksum(golden: GoldenStore) -> None:
    listed = set()
    for record in golden.manifest["cases"]:
        for entry in record["files"]:
            path = golden.root / entry["path"]
            listed.add(path)
            assert path.exists(), entry["path"]
            if path.is_file():
                assert sha256(path) == entry["sha256"], entry["path"]
    on_disk = {p for p in golden.root.rglob("*") if p.is_file() and p.name != "MANIFEST.json"}
    trees = [d for d in listed if d.is_dir()]
    unlisted = [
        str(p.relative_to(golden.root))
        for p in on_disk
        if p not in listed and not any(p.is_relative_to(d) for d in trees)
    ]
    assert not unlisted, unlisted[:10]


GROUPS = sorted({case_id.split("/")[0] for case_id in GoldenStore(Path(__file__).resolve().parent / "fixtures").ids()})


@pytest.mark.parametrize("group", GROUPS)
def test_comparator_accepts_expected_outputs(golden: GoldenStore, group: str) -> None:
    for case_id in golden.ids(f"{group}/"):
        case = golden.case(case_id)
        for entry in case.files("output"):
            name = entry["path"].rsplit("/", 1)[-1]
            if entry["format"] == "raw":
                continue
            golden.check(case, case.outputs(name), file=name)
