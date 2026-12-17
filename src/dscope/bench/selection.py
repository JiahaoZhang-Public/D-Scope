"""Strength selection over the benchmark's strength sweeps (paper Sec. 4.3, Tab. 1).

The paper selects strength **per sample**: within every method group (one SAE
unit and retrieval strategy, or Oracle Dense), each case-seed keeps the strength
with the largest Region SigLIP Delta; ties go to the lower LPIPS-out, then the
lower strength (:func:`select_lightweight_per_sample`,
:func:`select_per_sample_by_group`). It is a same-sample oracle operating point,
not a deployable strength policy. :func:`select_lightweight_operating_point`
instead picks one strength per method from the mean of a population.

A row competes only when it has no error, ``mask_valid`` is ``True`` and both
metrics are finite numbers. Condition names carry their strength as
``__rho<token>`` (or ``__g<token>``); :func:`method_group` strips it, mapping
``steering_vector__*`` to ``dense`` (Oracle Dense) and leaving the anchors
``no_intervention`` and ``prompt_rewrite`` (Oracle Prompt) as their own groups.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

from dscope.bench.runs import NO_INTERVENTION, PROMPT_REWRITE
from dscope.bench.schema import BenchmarkCase

__all__ = [
    "ANCHOR_GROUPS",
    "DENSE_GROUP",
    "LightweightOperatingPoint",
    "condition_parameters",
    "method_group",
    "select_lightweight_operating_point",
    "select_lightweight_per_sample",
    "select_per_sample_by_group",
]

_STRENGTH_RE = re.compile(r"(?:^|__)(?:g|rho)(?P<value>[0-9]+(?:p[0-9]+)?)$")
_K_RE = re.compile(r"(?:^|__)k(?P<value>[0-9]+)(?:__|$)")
_SWEEP_SUFFIX_RE = re.compile(r"(?:__k[0-9]+)?__(?:g|rho)[0-9]+(?:p[0-9]+)?$")
DENSE_GROUP = "dense"
ANCHOR_GROUPS: tuple[str, ...] = (NO_INTERVENTION, PROMPT_REWRITE)


@dataclass(frozen=True)
class LightweightOperatingPoint:
    """Operating point selected by the registered two-metric rule."""

    condition: str
    strength: float
    k: int | None
    region_delta: float
    lpips_out: float
    n: int
    selection_split: str = "dev"

    def to_dict(self) -> dict[str, Any]:
        """Return the operating point as a mapping."""
        return asdict(self)


def condition_parameters(condition: str) -> tuple[float, int | None]:
    """Parse registered condition tokens without accepting arbitrary names."""
    strength_match = _STRENGTH_RE.search(condition)
    if strength_match is None:
        raise ValueError(f"condition has no registered strength token: {condition}")
    strength = float(strength_match.group("value").replace("p", "."))
    k_match = _K_RE.search(condition)
    return strength, None if k_match is None else int(k_match.group("value"))


def _population(cases: Sequence[BenchmarkCase], split: str) -> set[str]:
    return {case.case_id for case in cases if split == "all" or case.split == "dev"}


def _is_candidate(row: Mapping[str, Any], population: set[str], key: tuple[str, int]) -> bool:
    region = row.get("region_delta")
    lpips = row.get("lpips_out")
    return bool(
        key[0] in population
        and not row.get("error")
        and row.get("mask_valid") is True
        and isinstance(region, (int, float))
        and isinstance(lpips, (int, float))
        and math.isfinite(float(region))
        and math.isfinite(float(lpips))
    )


def select_lightweight_operating_point(
    candidate_rows: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    cases: Sequence[BenchmarkCase],
    split: str = "dev",
) -> LightweightOperatingPoint:
    """Maximize mean regional delta, then prefer lower LPIPS and strength."""
    if not candidate_rows:
        raise ValueError("candidate rows must not be empty")
    if split not in {"dev", "all"}:
        raise ValueError("split must be 'dev' or 'all'")
    population = _population(cases, split)
    indexed: dict[str, dict[tuple[str, int], Mapping[str, Any]]] = {}
    for condition, rows in candidate_rows.items():
        valid: dict[tuple[str, int], Mapping[str, Any]] = {}
        for row in rows:
            key = (str(row.get("case_id", "")), int(row.get("seed", -1)))
            if _is_candidate(row, population, key):
                valid[key] = row
        indexed[condition] = valid
    common = set.intersection(*(set(rows) for rows in indexed.values()))
    if not common:
        raise ValueError(f"no common valid {split} population across candidates")

    candidates: list[LightweightOperatingPoint] = []
    for condition, rows_by_key in sorted(indexed.items()):
        strength, k = condition_parameters(condition)
        region_delta = math.fsum(float(rows_by_key[key]["region_delta"]) for key in common) / len(common)
        lpips_out = math.fsum(float(rows_by_key[key]["lpips_out"]) for key in common) / len(common)
        candidates.append(
            LightweightOperatingPoint(
                condition=condition,
                strength=strength,
                k=k,
                region_delta=region_delta,
                lpips_out=lpips_out,
                n=len(common),
                selection_split=split,
            )
        )
    return min(
        candidates,
        key=lambda item: (
            -item.region_delta,
            item.lpips_out,
            item.strength,
            math.inf if item.k is None else item.k,
            item.condition,
        ),
    )


def select_lightweight_per_sample(
    candidate_rows: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    cases: Sequence[BenchmarkCase],
    split: str = "all",
) -> list[dict[str, Any]]:
    """Select each case-seed's best strength before aggregating method rows.

    Conditions are visited in sorted name order; a later condition replaces the
    current choice only with a strictly better ``(region_delta, -lpips_out,
    -strength)`` rank, so exact ties keep the first condition in that order.
    Rows are returned sorted by ``(case_id, seed)``.
    """
    if not candidate_rows:
        raise ValueError("candidate rows must not be empty")
    if split not in {"dev", "all"}:
        raise ValueError("split must be 'dev' or 'all'")
    population = _population(cases, split)
    selected: dict[tuple[str, int], dict[str, Any]] = {}
    selected_keys: dict[tuple[str, int], tuple[float, float, float]] = {}
    for condition, rows in sorted(candidate_rows.items()):
        strength, k = condition_parameters(condition)
        for row in rows:
            key = (str(row.get("case_id", "")), int(row.get("seed", -1)))
            if not _is_candidate(row, population, key):
                continue
            rank = (
                float(row["region_delta"]),
                -float(row["lpips_out"]),
                -strength,
            )
            if key in selected_keys and rank <= selected_keys[key]:
                continue
            selected_keys[key] = rank
            selected[key] = {
                **row,
                "selected_condition": condition,
                "selected_strength": strength,
                "selected_k": k,
                "selection_split": split,
            }
    if not selected:
        raise ValueError(f"no valid {split} samples remain after evaluation")
    return [selected[key] for key in sorted(selected)]


def method_group(condition: str) -> str:
    """Name the swept method a condition belongs to; anchors are their own group.

    ``sae__<unit>__<retrieval>__rho0p3`` belongs to ``sae__<unit>__<retrieval>``
    and every ``steering_vector`` strength to ``dense`` (Oracle Dense).
    """
    if condition in ANCHOR_GROUPS:
        return condition
    group = _SWEEP_SUFFIX_RE.sub("", condition)
    if group == condition:
        raise ValueError(f"condition has no registered strength token: {condition}")
    return DENSE_GROUP if group == "steering_vector" else group


def select_per_sample_by_group(
    candidate_rows: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    cases: Sequence[BenchmarkCase],
    split: str = "all",
) -> dict[str, list[dict[str, Any]]]:
    """Per-sample strength selection within every method group.

    Anchor rows pass through unchanged apart from the selection fields, so all
    groups share one row format for seed aggregation.
    """
    if split not in {"dev", "all"}:
        raise ValueError("split must be 'dev' or 'all'")
    population = _population(cases, split)
    grouped: dict[str, dict[str, Sequence[Mapping[str, Any]]]] = {}
    for condition, rows in candidate_rows.items():
        grouped.setdefault(method_group(condition), {})[condition] = rows
    selected: dict[str, list[dict[str, Any]]] = {}
    for group, conditions in sorted(grouped.items()):
        if group in ANCHOR_GROUPS:
            rows_out = [
                {
                    **row,
                    "selected_condition": group,
                    "selected_strength": None,
                    "selected_k": None,
                    "selection_split": split,
                }
                for row in conditions[group]
                if str(row.get("case_id", "")) in population
            ]
        else:
            rows_out = select_lightweight_per_sample(conditions, cases=cases, split=split)
        selected[group] = [{**row, "method_group": group} for row in rows_out]
    return selected
