"""Benchmark populations, case-seed rows and fixed-shape generation batches.

Every observation is one ``(case, seed)`` row. Rows are case-major, then seed,
and are cut into fixed-shape batches whose tail is padded by repeating the
last row (``padding=True``); padding rows are generated but never stored or
measured. The initial noise of a row is ``torch.Generator(device).manual_seed(seed)``
(``dscope.steering.calibration.seeded_generators``), so all cases and all
conditions (references, SAE features, Oracle Dense) of a seed share its noise.

Phases: ``all`` is the whole benchmark (the paper run); ``development`` is the
200 cases of the 20 development targets (the residual-RMS calibration
population); ``frontier`` and ``test`` split the test targets of the full
protocol.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Literal

from dscope.bench.schema import BenchmarkCase

__all__ = ["CaseSeed", "Phase", "case_seed_rows", "cases_for_phase", "filter_case_ids", "fixed_batches"]

Phase = Literal["development", "frontier", "test", "all"]


@dataclass(frozen=True)
class CaseSeed:
    """One paired benchmark observation."""

    case: BenchmarkCase
    seed: int
    padding: bool = False


def cases_for_phase(
    cases: Sequence[BenchmarkCase],
    phase: Phase,
    *,
    frontier_contexts_per_target: int,
) -> list[BenchmarkCase]:
    """Resolve disjoint development/frontier/remaining-test case sets."""
    if phase == "all":
        return list(cases)
    if phase == "development":
        return [case for case in cases if case.split == "dev"]
    by_target: dict[str, list[BenchmarkCase]] = {}
    for case in cases:
        if case.split == "test":
            by_target.setdefault(case.target_id, []).append(case)
    frontier_ids: set[str] = set()
    for target_cases in by_target.values():
        ordered = sorted(target_cases, key=lambda case: case.case_id)
        frontier_ids.update(case.case_id for case in ordered[:frontier_contexts_per_target])
    if phase == "frontier":
        return [case for case in cases if case.case_id in frontier_ids]
    if phase == "test":
        return [case for case in cases if case.split == "test" and case.case_id not in frontier_ids]
    raise ValueError(f"unsupported benchmark phase: {phase}")


def case_seed_rows(cases: Sequence[BenchmarkCase], seeds: Sequence[int]) -> list[CaseSeed]:
    """Case-major rows: every seed of the first case, then of the second, and so on."""
    return [CaseSeed(case=case, seed=int(seed)) for case in cases for seed in seeds]


def fixed_batches(rows: Sequence[CaseSeed], batch_size: int) -> Iterable[tuple[CaseSeed, ...]]:
    """Yield fixed-shape batches, marking duplicated tail rows as padding."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    for start in range(0, len(rows), batch_size):
        batch = list(rows[start : start + batch_size])
        if not batch:
            continue
        while len(batch) < batch_size:
            row = batch[-1]
            batch.append(CaseSeed(case=row.case, seed=row.seed, padding=True))
        yield tuple(batch)


def filter_case_ids(cases: list[BenchmarkCase], case_ids: Sequence[str] | None) -> list[BenchmarkCase]:
    """Keep the requested case IDs in benchmark order; unknown IDs are an error."""
    if not case_ids:
        return cases
    requested = set(case_ids)
    filtered = [case for case in cases if case.case_id in requested]
    found = {case.case_id for case in filtered}
    missing = sorted(requested - found)
    if missing:
        raise ValueError(f"unknown benchmark case IDs: {missing}")
    return filtered
