"""Golden-fixture access and the ``dscope-golden.v1`` comparison rules (shared by all golden tests).

Fixtures are reference outputs of the legacy implementation (see ``README.md``).
A test fetches a case with ``golden.case(case_id)``, feeds ``case.inputs()`` to the
ported code and checks the result with ``golden.check(case, actual)``.

Comparison rules (from ``MANIFEST.json`` ``compare_semantics``):

- ``exact``: tensors have the same dtype, shape and bitwise-equal values (NaN equals
  NaN); JSON values are deeply equal.
- ``allclose``: tensors have the same dtype and shape and satisfy
  ``|actual - expected| <= atol + rtol * |expected|`` (NaN equals NaN); integer and
  bool tensors are always exact. JSON values have the same structure, exact
  non-float leaves and float leaves within tolerance.
- ``informational``: the value is recorded but never compared (digests of float32
  bytes and other values with no tolerance-based form); the test must still
  produce it. Used only in ``compare.overrides`` for one file or key.
- Values under a key named ``informational`` are never compared.
- ``raw`` output files are compared byte for byte.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import load_file

FORMAT_VERSION = "dscope-golden.v1"
INFORMATIONAL = "informational"
MODES = frozenset({"exact", "allclose", INFORMATIONAL})


@dataclass(frozen=True)
class Spec:
    mode: str
    atol: float = 0.0
    rtol: float = 0.0

    @classmethod
    def parse(cls, raw: Mapping[str, Any]) -> Spec:
        mode = str(raw["mode"])
        if mode not in MODES:
            raise ValueError(f"unknown compare mode {mode!r}")
        return cls(mode=mode, atol=float(raw.get("atol", 0.0)), rtol=float(raw.get("rtol", 0.0)))


@dataclass(frozen=True)
class GoldenCase:
    root: Path
    record: Mapping[str, Any]

    @property
    def id(self) -> str:
        return str(self.record["id"])

    @property
    def params(self) -> Mapping[str, Any]:
        return self.record.get("params", {})

    @property
    def dir(self) -> Path:
        return self.root / self.id

    def files(self, role: str) -> list[Mapping[str, Any]]:
        return [f for f in self.record["files"] if f["role"] == role]

    def _load(self, role: str, name: str) -> Any:
        path = self.dir / name
        if not path.exists():
            raise FileNotFoundError(f"{self.id}: no {role} file {name!r}")
        if name.endswith(".safetensors"):
            return load_file(path)
        if name.endswith(".json"):
            return json.loads(path.read_text(encoding="utf-8"))
        return path

    def inputs(self, name: str | None = None) -> Any:
        """Return ``inputs.safetensors`` / ``inputs.json`` (or the named input file/tree path)."""
        return self._load("input", name or self._default_name("input"))

    def outputs(self, name: str | None = None) -> Any:
        """Return the stored expected outputs (``outputs.safetensors`` / ``outputs.json`` by default)."""
        return self._load("output", name or self._default_name("output"))

    def path(self, relative: str) -> Path:
        """Path of a raw input/output file or tree inside the case directory."""
        return self.dir / relative

    def _default_name(self, role: str) -> str:
        stem = "inputs" if role == "input" else "outputs"
        for suffix in (".safetensors", ".json"):
            if (self.dir / f"{stem}{suffix}").exists():
                return f"{stem}{suffix}"
        raise FileNotFoundError(f"{self.id}: no {stem}.safetensors or {stem}.json")

    def spec(self, file_name: str, key: str | None = None) -> Spec:
        compare = self.record["compare"]
        overrides = compare.get("overrides", {})
        if key is not None and f"{file_name}#{key}" in overrides:
            return Spec.parse(overrides[f"{file_name}#{key}"])
        if file_name in overrides:
            return Spec.parse(overrides[file_name])
        return Spec.parse(compare["default"])


def _assert_tensor(actual: torch.Tensor, expected: torch.Tensor, spec: Spec, where: str) -> None:
    assert isinstance(actual, torch.Tensor), f"{where}: expected a tensor, got {type(actual).__name__}"
    assert actual.dtype == expected.dtype, f"{where}: dtype {actual.dtype} != {expected.dtype}"
    shapes = (tuple(actual.shape), tuple(expected.shape))
    assert shapes[0] == shapes[1], f"{where}: shape {shapes[0]} != {shapes[1]}"
    actual = actual.detach().cpu()
    exact = spec.mode == "exact" or not (expected.is_floating_point() or expected.is_complex())
    if exact:
        if expected.is_floating_point():
            same = (actual == expected) | (torch.isnan(actual) & torch.isnan(expected))
            assert bool(same.all()), f"{where}: not bitwise equal (max |diff| {_max_diff(actual, expected)})"
        else:
            assert torch.equal(actual, expected), f"{where}: values differ"
        return
    torch.testing.assert_close(
        actual, expected, atol=spec.atol, rtol=spec.rtol, equal_nan=True, msg=lambda m: f"{where}: {m}"
    )


def _max_diff(actual: torch.Tensor, expected: torch.Tensor) -> float:
    diff = (actual.double() - expected.double()).abs()
    diff = torch.nan_to_num(diff, nan=0.0)
    return float(diff.max()) if diff.numel() else 0.0


def _assert_json(actual: Any, expected: Any, spec: Spec, where: str) -> None:
    if isinstance(expected, Mapping):
        assert isinstance(actual, Mapping), f"{where}: expected an object, got {type(actual).__name__}"
        keys = {k for k in expected if k != INFORMATIONAL}
        actual_keys = {k for k in actual if k != INFORMATIONAL}
        missing, extra = sorted(keys - actual_keys), sorted(actual_keys - keys)
        assert actual_keys == keys, f"{where}: keys differ: missing {missing}, extra {extra}"
        for key in sorted(keys):
            _assert_json(actual[key], expected[key], spec, f"{where}.{key}")
        return
    if isinstance(expected, list):
        assert isinstance(actual, (list, tuple)), f"{where}: expected a list, got {type(actual).__name__}"
        assert len(actual) == len(expected), f"{where}: length {len(actual)} != {len(expected)}"
        for index, (a, e) in enumerate(zip(actual, expected, strict=True)):
            _assert_json(a, e, spec, f"{where}[{index}]")
        return
    if isinstance(expected, float) and not isinstance(expected, bool):
        is_number = isinstance(actual, (int, float)) and not isinstance(actual, bool)
        assert is_number, f"{where}: expected a number, got {actual!r}"
        a, e = float(actual), expected
        if math.isnan(e):
            assert math.isnan(a), f"{where}: {a!r} != NaN"
        elif spec.mode == "exact":
            assert a == e, f"{where}: {a!r} != {e!r}"
        else:
            bound = spec.atol + spec.rtol * abs(e)
            assert abs(a - e) <= bound, f"{where}: {a!r} vs {e!r} beyond atol={spec.atol}, rtol={spec.rtol}"
        return
    int_expected = isinstance(expected, int) and not isinstance(expected, bool)
    if int_expected and isinstance(actual, float) and spec.mode == "allclose":
        assert abs(actual - expected) <= spec.atol + spec.rtol * abs(expected), f"{where}: {actual!r} vs {expected!r}"
        return
    assert actual == expected, f"{where}: {actual!r} != {expected!r}"


class GoldenStore:
    """Read access to ``tests/golden/fixtures``."""

    def __init__(self, root: Path) -> None:
        self.root = root

    @cached_property
    def manifest(self) -> Mapping[str, Any]:
        path = self.root / "MANIFEST.json"
        if not path.exists():
            pytest.skip("golden fixtures are not present")
        manifest = json.loads(path.read_text(encoding="utf-8"))
        assert manifest["format_version"] == FORMAT_VERSION, manifest["format_version"]
        return manifest

    @cached_property
    def _cases(self) -> dict[str, Mapping[str, Any]]:
        return {case["id"]: case for case in self.manifest["cases"]}

    def ids(self, prefix: str = "") -> list[str]:
        """Case IDs starting with ``prefix`` (e.g. ``"sae/"``), sorted."""
        return sorted(case_id for case_id in self._cases if case_id.startswith(prefix))

    def case(self, case_id: str) -> GoldenCase:
        if case_id not in self._cases:
            skipped = [s for s in self.manifest.get("skipped", []) if s.get("case") in (case_id, "*")]
            if skipped:
                pytest.skip(f"golden case {case_id} was skipped by the generator: {skipped[0].get('reason')}")
            raise KeyError(f"unknown golden case {case_id!r}")
        return GoldenCase(self.root, self._cases[case_id])

    def check(self, case: GoldenCase, actual: Any, *, file: str | None = None) -> None:
        """Compare ``actual`` with the case's expected output file under its compare spec.

        ``actual`` is a mapping of tensor names (for ``.safetensors``) or top-level JSON keys
        (for ``.json``) to values, or a path to a raw file/tree for ``raw`` outputs.
        """
        name = file or case._default_name("output")
        expected = case.outputs(name)
        where = f"{case.id}/{name}"
        if isinstance(expected, Path):
            _assert_raw(Path(actual), expected, where)
            return
        assert isinstance(actual, Mapping), f"{where}: pass a mapping of outputs, got {type(actual).__name__}"
        missing = sorted(set(expected) - set(actual) - {INFORMATIONAL})
        assert not missing, f"{where}: missing outputs {missing}"
        for key in sorted(k for k in expected if k != INFORMATIONAL):
            spec = case.spec(name, key)
            if spec.mode == INFORMATIONAL:
                continue
            if name.endswith(".safetensors"):
                _assert_tensor(actual[key], expected[key], spec, f"{where}#{key}")
            else:
                _assert_json(_jsonable(actual[key]), expected[key], spec, f"{where}#{key}")


def _jsonable(value: Any) -> Any:
    """Round-trip through JSON the way the generator serialized values (tuples → lists, etc.)."""
    return json.loads(json.dumps(value, default=_json_default, allow_nan=True))


def _json_default(value: Any) -> Any:
    if hasattr(value, "tolist"):
        return value.tolist()
    if hasattr(value, "__dataclass_fields__"):
        return {name: getattr(value, name) for name in value.__dataclass_fields__}
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"not JSON-serializable: {type(value).__name__}")


def _assert_raw(actual: Path, expected: Path, where: str) -> None:
    if expected.is_dir():
        exp = sorted(p.relative_to(expected) for p in expected.rglob("*") if p.is_file())
        act = sorted(p.relative_to(actual) for p in actual.rglob("*") if p.is_file())
        assert act == exp, f"{where}: file sets differ"
        for rel in exp:
            _assert_raw(actual / rel, expected / rel, f"{where}/{rel}")
        return
    if actual.read_bytes() == expected.read_bytes():
        return
    if sys.version_info < (3, 12) and expected.suffix == ".csv":
        # statistics.stdev is correctly rounded from Python 3.12 (the fixture platform's version); on
        # earlier versions a standard deviation can differ in the last bit, which changes the printed
        # digits. There, a table must still match cell by cell, with numbers equal to within 1e-12.
        _assert_csv_close(actual, expected, where)
        return
    raise AssertionError(f"{where}: bytes differ")


def _assert_csv_close(actual: Path, expected: Path, where: str) -> None:
    with actual.open(newline="", encoding="utf-8") as a, expected.open(newline="", encoding="utf-8") as e:
        ours, theirs = list(csv.reader(a)), list(csv.reader(e))
    assert len(ours) == len(theirs), f"{where}: row counts differ"
    for index, (mine, reference) in enumerate(zip(ours, theirs, strict=True)):
        assert len(mine) == len(reference), f"{where}: row {index} has a different number of cells"
        for column, (a_cell, e_cell) in enumerate(zip(mine, reference, strict=True)):
            if a_cell == e_cell:
                continue
            try:
                close = math.isclose(float(a_cell), float(e_cell), rel_tol=1e-12, abs_tol=1e-15)
            except ValueError:
                close = False
            assert close, f"{where}: row {index} column {column}: {a_cell!r} != {e_cell!r}"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
