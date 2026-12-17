"""The package tree matches docs/architecture.md and every subpackage imports cleanly."""

from __future__ import annotations

import importlib
import pkgutil
import re

import pytest

import dscope

EXPECTED_MODULES = (
    "dscope.config",
    "dscope.runtime",
    "dscope.models",
    "dscope.hooks",
    "dscope.data",
    "dscope.sae",
    "dscope.train",
    "dscope.train.streams",
    "dscope.evaluate",
    "dscope.evidence",
    "dscope.index",
    "dscope.retrieval",
    "dscope.steering",
    "dscope.bench",
    "dscope.bench.metrics",
    "dscope.applications",
    "dscope.applications.suppression",
    "dscope.applications.readout",
    "dscope.hub",
    "dscope.cli",
)


ALL_MODULES = tuple(sorted(info.name for info in pkgutil.walk_packages(dscope.__path__, prefix="dscope.")))


@pytest.mark.parametrize("name", EXPECTED_MODULES)
def test_module_imports_and_is_documented(name: str) -> None:
    module = importlib.import_module(name)
    assert module.__doc__, f"{name} needs a module docstring stating its layer role"


def test_no_undocumented_subpackages() -> None:
    """Every subpackage, and every module directly under ``dscope``, is a documented layer."""
    found = {
        info.name
        for info in pkgutil.walk_packages(dscope.__path__, prefix="dscope.")
        if info.ispkg or info.name.count(".") == 1
    }
    assert found == set(EXPECTED_MODULES)


@pytest.mark.parametrize("name", ALL_MODULES)
def test_every_module_has_a_docstring(name: str) -> None:
    assert importlib.import_module(name).__doc__, f"{name} needs a module docstring"


def test_version() -> None:
    assert re.fullmatch(r"\d+\.\d+\.\d+((a|b|rc)\d+)?(\.post\d+)?(\.dev\d+)?", dscope.__version__)
    assert dscope.__version__ == "1.0.0"


def test_distribution_version_matches_package() -> None:
    from importlib.metadata import version

    assert version("d-scope") == dscope.__version__


def test_package_is_typed() -> None:
    from importlib.resources import files

    assert files("dscope").joinpath("py.typed").is_file()


def test_sdist_lists_its_contents_and_leaves_out_the_golden_fixtures() -> None:
    """The sdist does not follow the VCS (``.gitignore`` re-includes the ~30 MB golden fixtures)."""
    tomllib = pytest.importorskip("tomllib")
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    build = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["hatch"]["build"]
    sdist = build["targets"]["sdist"]

    assert sdist["ignore-vcs"] is True
    required = {"/src", "/configs", "/benchmarks", "/docs", "/tests", "/pyproject.toml", "/LICENSE"}
    assert required <= set(sdist["include"])
    assert all((root / entry.lstrip("/")).exists() for entry in sdist["include"])
    assert {"/tests/golden/fixtures", "__pycache__", ".pytest_cache"} <= set(sdist["exclude"])
    assert build["targets"]["wheel"]["force-include"] == {"benchmarks/fsgs": "dscope/bench/_fsgs"}
