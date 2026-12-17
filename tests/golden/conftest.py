"""Golden-test fixtures; the loader and comparison rules live in ``golden_support``."""

from __future__ import annotations

from pathlib import Path

import pytest
from golden_support import GoldenStore


@pytest.fixture(scope="session")
def golden(golden_dir: Path) -> GoldenStore:
    """Golden fixture store for ``tests/golden``."""
    return GoldenStore(golden_dir)
