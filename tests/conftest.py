"""Shared pytest fixtures and marker handling for d-scope.

Markers (declared in ``pyproject.toml``):

- ``gpu``: skipped automatically when no CUDA device is visible.
- ``repro``: skipped automatically when ``DSCOPE_REPRO_DATA`` is unset; the
  ``repro_data_dir`` fixture returns that directory, and fixtures such as
  ``dictionary_evaluation_dir`` one staged artifact inside it (skipped when
  absent). A test whose data is not a downloadable paper artifact names its
  own variable with ``pytest.mark.repro(env="NAME")`` and is skipped when
  ``NAME`` is unset.
- ``slow`` and ``network``: never skipped here; deselect them with ``-m``.
- ``notebooks``: executes the example notebooks (``tests/examples``); those
  tests skip themselves without the ``notebooks`` extra.

The ``unlearncanvas_resources`` fixture returns a verified UnlearnCanvas prompt
root (``$DSCOPE_UNLEARNCANVAS_RESOURCES`` or an already populated user cache)
and skips the test otherwise; it never downloads.

CI runs ``pytest -m "not gpu and not repro and not network"``.
"""

from __future__ import annotations

import os
from functools import cache
from pathlib import Path

import pytest

REPRO_DATA_ENV = "DSCOPE_REPRO_DATA"
TESTS_DIR = Path(__file__).resolve().parent
GOLDEN_FIXTURES_DIR = TESTS_DIR / "golden" / "fixtures"


@cache
def cuda_available() -> bool:
    """Return whether torch can see a CUDA (or ROCm) device, importing torch lazily."""
    import torch

    return bool(torch.cuda.is_available())


def repro_data_root(env: str = REPRO_DATA_ENV) -> Path | None:
    """Return the directory named by ``env`` (default: the paper artifacts at ``DSCOPE_REPRO_DATA``), if set."""
    value = os.environ.get(env, "").strip()
    return Path(value).expanduser() if value else None


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    skip_gpu = pytest.mark.skip(reason="requires a CUDA device")
    skip_repro = pytest.mark.skip(reason=f"set {REPRO_DATA_ENV} to the downloaded paper-artifact directory")
    for item in items:
        if "gpu" in item.keywords and not cuda_available():
            item.add_marker(skip_gpu)
        repro = item.get_closest_marker("repro")
        if repro is None:
            continue
        env = str(repro.kwargs.get("env", REPRO_DATA_ENV))
        if repro_data_root(env) is None:
            reason = f"set {env} to the directory this test reads"
            item.add_marker(skip_repro if env == REPRO_DATA_ENV else pytest.mark.skip(reason=reason))


@pytest.fixture(scope="session")
def golden_dir() -> Path:
    """Directory holding golden-equivalence fixtures (``tests/golden/fixtures``)."""
    return GOLDEN_FIXTURES_DIR


@pytest.fixture(scope="session")
def repro_data_dir() -> Path:
    """Directory of downloaded paper artifacts; skips the test when ``DSCOPE_REPRO_DATA`` is unset or missing."""
    root = repro_data_root()
    if root is None:
        pytest.skip(f"set {REPRO_DATA_ENV} to the downloaded paper-artifact directory")
    if not root.is_dir():
        pytest.fail(f"{REPRO_DATA_ENV}={root} is not a directory")
    return root


def repro_subdirectory(root: Path, name: str, *legacy_names: str) -> Path:
    """Return ``root / name``, or the first existing legacy name of a staging layout made before a rename.

    Skips the test when none exists: the directory is one staged artifact among several.
    """
    for candidate in (name, *legacy_names):
        path = root / candidate
        if path.is_dir():
            return path
    pytest.skip(f"{REPRO_DATA_ENV} has no {name}/ directory")


@pytest.fixture(scope="session")
def steering_benchmark_run_dir(repro_data_dir: Path) -> Path:
    """The archived steering-benchmark run (``steering_benchmark_run/``; staged as ``e303_run/`` before)."""
    return repro_subdirectory(repro_data_dir, "steering_benchmark_run", "e303_run")


@pytest.fixture(scope="session")
def dictionary_evaluation_dir(repro_data_dir: Path) -> Path:
    """The archived evaluation of the 150 dictionaries (``dictionary_evaluation/``; staged as ``e102_eval/`` before)."""
    return repro_subdirectory(repro_data_dir, "dictionary_evaluation", "e102_eval")


@pytest.fixture(scope="session")
def unlearncanvas_resources() -> Path:
    """Verified UnlearnCanvas anchor-prompt root; skips when neither the override nor the cache has the files.

    A set ``$DSCOPE_UNLEARNCANVAS_RESOURCES`` that does not hold the pinned files fails the test.
    """
    from dscope.applications.suppression.resources import (
        RESOURCE_ROOT_ENV,
        ResourceError,
        ensure_unlearncanvas_resources,
    )

    if os.environ.get(RESOURCE_ROOT_ENV, "").strip():
        return ensure_unlearncanvas_resources()
    try:
        return ensure_unlearncanvas_resources(download=False)
    except ResourceError as error:
        pytest.skip(f"set {RESOURCE_ROOT_ENV} to run tests on the UnlearnCanvas prompts: {error}")


@pytest.fixture(scope="session")
def cuda_device() -> str:
    """Name of the CUDA device to use; skips the test when none is visible."""
    if not cuda_available():
        pytest.skip("requires a CUDA device")
    return "cuda"
