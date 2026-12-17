"""Shared fixtures for the paper figure and table tests.

``paper/`` is a repository-level package (not installed with ``dscope``), so the
repository root is put on ``sys.path`` here; ``tests/paper`` is added for the
``paper_test_support`` helpers.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for entry in (ROOT, HERE):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))


@pytest.fixture(scope="session")
def reference_dir() -> Path:
    """Fixtures copied or extracted from the paper (``tests/paper/fixtures/reference``)."""
    return HERE / "fixtures" / "reference"


@pytest.fixture(scope="session")
def rendered_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Every paper item rendered once into a temporary directory."""
    from paper.render import render

    out = tmp_path_factory.mktemp("paper")
    render(["all"], out)
    return out
