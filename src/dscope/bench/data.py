"""The packaged FSGS-Bench data: target specifications, ``benchmark.jsonl``, ``splits.json`` and the datasheet.

The files live in ``benchmarks/fsgs/`` of the repository. A built wheel ships
them as package data under ``dscope/bench/_fsgs/`` (hatch ``force-include``);
an editable install reads them from the repository checkout. Commands that take
``--benchmark`` or ``--specs`` default to these files.
"""

from __future__ import annotations

from pathlib import Path

from dscope.bench.schema import BenchmarkCase, load_cases

__all__ = [
    "BENCHMARK_SHA256",
    "SPLITS_SHA256",
    "benchmark_path",
    "benchmark_root",
    "load_benchmark",
    "specs_dir",
    "splits_path",
]

# SHA-256 of the packaged ``benchmark.jsonl`` and ``splits.json``; the paper
# run configuration pins the same digests.
BENCHMARK_SHA256 = "c3aa495b0de111aeb15e51199bd90543ed4b1f9fbb428793c8dedeb2060bcf1f"
SPLITS_SHA256 = "68b310d66db8ad9609100d2467c709bd8d599877a096ae89ea6da3fe89b1061f"

_PACKAGED = Path(__file__).resolve().parent / "_fsgs"
_CHECKOUT = Path(__file__).resolve().parents[3] / "benchmarks" / "fsgs"


def benchmark_root() -> Path:
    """Directory holding ``specs/``, ``benchmark.jsonl``, ``splits.json`` and ``DATASHEET.md``."""
    for candidate in (_PACKAGED, _CHECKOUT):
        if (candidate / "benchmark.jsonl").is_file():
            return candidate
    raise FileNotFoundError("the packaged FSGS-Bench data is missing; reinstall d-scope or pass --benchmark")


def benchmark_path() -> Path:
    """Path of the packaged ``benchmark.jsonl`` (1,000 cases)."""
    return benchmark_root() / "benchmark.jsonl"


def splits_path() -> Path:
    """Path of the packaged ``splits.json``."""
    return benchmark_root() / "splits.json"


def specs_dir() -> Path:
    """Directory of the five authored topic specifications (``<topic>.yaml``)."""
    return benchmark_root() / "specs"


def load_benchmark() -> list[BenchmarkCase]:
    """Load the packaged benchmark records in file order."""
    return load_cases(benchmark_path())
