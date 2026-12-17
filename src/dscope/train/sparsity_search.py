"""Matched-sparsity search for the L1 and JumpReLU dictionaries (paper App. B, Tab. 3).

Training layer. Every tuned cell (model, layer, input setting, L1 or JumpReLU) selects, among
short 20k-update trials, the one with the lowest held-out validation MSE whose validation mean
L0 lies in ``[TARGET_L0_MIN, TARGET_L0_MAX] = [64, 100]``. The selections of the paper's 100
tuned cells came from three stages:

1. **Coefficient grid** (:func:`build_tuning_units`): five sparsity coefficients per cell on all
   five layers (500 trials); JumpReLU trials use ``jumprelu_initial_l0 = 100``.
   :func:`select_tuning_coefficient` keeps the minimum-MSE coefficient inside the target (ties:
   lower coefficient, then trial ID) and marks the cell ``sparsity_unmatched`` or
   ``incomplete`` otherwise.
2. **Layer-14 adaptive search**: a response-informed first round
   (:func:`build_layer14_round1_units`) followed by rounds for the still-unmatched cells that
   interpolate the monotone (pool-adjacent-violators) log-log response of L0 to the search value
   towards L0 = 80, or extrapolate it with a bounded slope (:func:`propose_layer14_round_units`,
   :func:`propose_layer14_target_grid_units`). L1 searches the sparsity coefficient; JumpReLU
   searches the initial-L0 target at a fixed coefficient.
3. **Layers 2, 8, 20, 26**: L1 cells reuse their own grid response; JumpReLU cells scale the
   layer-14 initial-L0 response curve by the local ``initial_l0 = 100`` anchor
   (:func:`propose_remaining_initial_units`), then refine on a dense L0 target grid
   (:func:`propose_remaining_target_grid_units`).

Stages 2 and 3 select with :func:`select_cells` (minimum MSE inside the target; ties: trial ID).
Only the pure decision steps live here; placing trials on workers and experiment logging are
execution concerns. The selected values are frozen in ``configs/paper/dictionaries/units.yaml``
and turned into training units by :mod:`dscope.train.units`.
"""

from __future__ import annotations

import dataclasses
import math
import statistics
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any, Literal, cast

from dscope.train.units import (
    LAYERS,
    MODELS,
    NORMALIZATIONS,
    TARGET_L0_MAX,
    TARGET_L0_MIN,
    TUNED_SAE_TYPES,
    CellKey,
    ModelId,
    TunedSAEType,
    core_unit_config,
    normalization_config,
    tuned_cells,
    tuning_unit_id,
)

# Legacy artifact schema of aggregate_tuning_results; kept so existing tuning results stay readable.
TUNING_RESULTS_SCHEMA = "e102-parameter-tuning-results.v1"

TUNING_STEPS = 20_000
GRID_SIZE = 5
GRID_JUMPRELU_INITIAL_L0 = 100
REFERENCE_LAYER = 14
REMAINING_LAYERS = (2, 8, 20, 26)
TARGET_L0_CENTER = 80.0
VANILLA_COEFFICIENT_MIN = 1e-8
VANILLA_COEFFICIENT_MAX = 1.0
JUMPRELU_INITIAL_L0_MIN = 8
JUMPRELU_INITIAL_L0_MAX = 18_424
JUMPRELU_DEFAULT_COEFFICIENT = 1e-4
LAYER14_TARGET_GRID = (68.0, 80.0, 96.0)
REMAINING_TARGET_GRID = (65.0, 70.0, 75.0, 80.0, 85.0, 90.0, 95.0, 99.0)

# Layer-14 round 1: L1 coefficients around the log-log interpolated grid response, and JumpReLU
# initial-L0 targets scaled from the grid response.
LAYER14_VANILLA_CENTERS: dict[ModelId, dict[str, float]] = {
    "sana_sprint_0.6b": {
        "none": 0.014908013357062593,
        "mean_center_mean": 0.015531525657090884,
        "mean_center_geometric_median": 0.015531078288131444,
        "layernorm_sqrt_d": 0.048288180637834466,
        "rms": 0.0013527693464837922,
    },
    "nitro_1_pixart_0.6b": {
        "none": 0.00698016633949315,
        "mean_center_mean": 0.004413862482140618,
        "mean_center_geometric_median": 0.004407267339537461,
        "layernorm_sqrt_d": 0.07474459738999491,
        "rms": 0.0019948918900022034,
    },
}
LAYER14_VANILLA_MULTIPLIERS = (0.8, 1.0, 1.25)
LAYER14_JUMPRELU_INITIAL_L0: dict[ModelId, dict[str, tuple[int, ...]]] = {
    "sana_sprint_0.6b": {
        "none": (256, 352, 464, 608),
        "mean_center_mean": (100,),
        "mean_center_geometric_median": (100,),
        "layernorm_sqrt_d": (256, 352, 480, 640),
        "rms": (320, 432, 576, 768),
    },
    "nitro_1_pixart_0.6b": {
        "none": (160, 224, 304, 416),
        "mean_center_mean": (128, 192, 256, 336),
        "mean_center_geometric_median": (128, 192, 256, 336),
        "layernorm_sqrt_d": (160, 224, 304, 416),
        "rms": (160, 224, 304, 416),
    },
}
# Round-1 confirmation coefficient of the two JumpReLU cells already matched by the grid.
LAYER14_JUMPRELU_CONFIRMATION_COEFFICIENTS: dict[tuple[ModelId, str], float] = {
    ("sana_sprint_0.6b", "mean_center_mean"): 1e-4,
    ("sana_sprint_0.6b", "mean_center_geometric_median"): 1e-3,
}


# ---------------------------------------------------------------------------
# Short-trial unit configs
# ---------------------------------------------------------------------------


def short_trial_config(
    *,
    layer: int,
    normalization_id: str,
    sae_type: TunedSAEType,
    coefficient: float,
    initial_l0: int | None,
) -> dict[str, Any]:
    """The activation, normalization, SAE, training and checkpoint blocks of one 20k-update trial."""
    return {
        "activation": {"layer": layer, "hook": "block_output"},
        "normalization": normalization_config(normalization_id),
        "sae": {
            "type": sae_type,
            "expansion_factor": 16,
            "auxk_coef": 0.0,
            "sparsity_coefficient": coefficient,
            "jumprelu_initial_l0": initial_l0,
            "jumprelu_threshold_calibration_tokens": 4096,
            "decoder_unit_norm": True,
        },
        "training": {
            "steps": TUNING_STEPS,
            "batch_size_tokens": 4096,
            "lr": 1e-4,
            "seed": 0,
            "compute_dtype": "bf16",
            "optimizer_fused": True,
            "sparsity_warmup_steps": 10_000,
        },
        "checkpoint": {
            "every_steps": 0,
            "keep_optimizer": False,
            "best_keep_optimizer": False,
            "save_final": False,
            "save_best": False,
        },
    }


# ---------------------------------------------------------------------------
# Stage 1: coefficient grid
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CoefficientTrial:
    """One completed coefficient-grid trial."""

    unit_id: str
    model: ModelId
    layer: int
    normalization: str
    sae_type: TunedSAEType
    coefficient: float
    steps: int
    validation_mean_l0: float
    validation_mse: float
    status: Literal["complete", "failed"] = "complete"

    def __post_init__(self) -> None:
        if self.layer not in LAYERS:
            raise ValueError(f"unregistered layer: {self.layer}")
        if self.coefficient <= 0:
            raise ValueError("coefficient must be positive")
        if self.steps != TUNING_STEPS:
            raise ValueError("tuning trials must stop at 20,000 steps")
        if self.validation_mean_l0 < 0 or self.validation_mse < 0:
            raise ValueError("validation sparsity and MSE must be non-negative")

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CoefficientSelection:
    """Grid selection result for one model/layer/normalization/SAE cell."""

    model: ModelId
    layer: int
    normalization: str
    sae_type: TunedSAEType
    status: Literal["selected", "sparsity_unmatched", "incomplete"]
    selected_coefficient: float | None
    selected_unit_id: str | None
    validation_mean_l0: float | None
    validation_mse: float | None
    candidate_count: int

    @property
    def full_training_eligible(self) -> bool:
        return self.status == "selected"

    def as_dict(self) -> dict[str, Any]:
        return {**asdict(self), "full_training_eligible": self.full_training_eligible}


def _coefficient_grid_for(
    coefficient_grids: Mapping[str, Any],
    *,
    model: ModelId,
    normalization: str,
    sae_type: TunedSAEType,
) -> list[float]:
    """Resolve either a global family grid or a model/normalization-specific grid."""
    raw: Any
    if sae_type in coefficient_grids:
        raw = coefficient_grids[sae_type]
    else:
        try:
            raw = coefficient_grids[model][normalization][sae_type]
        except (KeyError, TypeError) as exc:
            raise ValueError(f"missing coefficient grid for {model}/{normalization}/{sae_type}") from exc
    if not isinstance(raw, list):
        raise TypeError(f"coefficient grid for {model}/{normalization}/{sae_type} must be a list")
    values = [float(value) for value in raw]
    if len(values) != GRID_SIZE or len(set(values)) != GRID_SIZE:
        raise ValueError(f"{sae_type} coefficient grid must contain five distinct values")
    if any(value <= 0 for value in values):
        raise ValueError(f"{sae_type} coefficient values must be positive")
    if values != sorted(values):
        raise ValueError(f"{sae_type} coefficient grid must be ascending")
    return values


def build_tuning_units(coefficient_grids: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Expand the coefficient grid into exactly 500 trial unit configs."""
    units: list[dict[str, Any]] = []
    for model in MODELS:
        for layer in LAYERS:
            for normalization_id, _ in NORMALIZATIONS:
                for sae_type in TUNED_SAE_TYPES:
                    grid = _coefficient_grid_for(
                        coefficient_grids,
                        model=model,
                        normalization=normalization_id,
                        sae_type=sae_type,
                    )
                    for coefficient_index, coefficient in enumerate(grid):
                        body = short_trial_config(
                            layer=layer,
                            normalization_id=normalization_id,
                            sae_type=sae_type,
                            coefficient=coefficient,
                            initial_l0=GRID_JUMPRELU_INITIAL_L0 if sae_type == "jumprelu" else None,
                        )
                        units.append(
                            {
                                "id": tuning_unit_id(model, layer, normalization_id, sae_type, coefficient_index),
                                "model": model,
                                "activation": body["activation"],
                                "normalization_id": normalization_id,
                                "normalization": body["normalization"],
                                "sae": body["sae"],
                                "training": body["training"],
                                "checkpoint": body["checkpoint"],
                            }
                        )
    if len(units) != 500 or len({str(unit["id"]) for unit in units}) != 500:
        raise RuntimeError("tuning matrix must contain 500 unique units")
    return units


def shard_tuning_units(units: list[dict[str, Any]]) -> dict[tuple[ModelId, int], list[dict[str, Any]]]:
    """Group grid trials into the ten model/layer jobs that share one activation forward."""
    shards: dict[tuple[ModelId, int], list[dict[str, Any]]] = {}
    for unit in units:
        model = unit.get("model")
        layer = int(unit.get("activation", {}).get("layer", -1))
        if model not in MODELS or layer not in LAYERS:
            raise ValueError("tuning unit has an unregistered model or layer")
        key = (cast(ModelId, model), layer)
        shards.setdefault(key, []).append(core_unit_config(unit))
    if len(shards) != 10 or any(len(shard) != 50 for shard in shards.values()):
        raise RuntimeError("tuning must resolve to ten 50-unit model/layer jobs")
    return shards


def select_tuning_coefficient(trials: list[CoefficientTrial]) -> CoefficientSelection:
    """Select the minimum-MSE coefficient inside [64, 100]; otherwise block full training."""
    if len(trials) != GRID_SIZE:
        raise ValueError("coefficient selection requires exactly five trials")
    first = trials[0]
    identity = (first.model, first.layer, first.normalization, first.sae_type)
    if any((trial.model, trial.layer, trial.normalization, trial.sae_type) != identity for trial in trials):
        raise ValueError("coefficient trials do not belong to one tuning cell")
    if len({trial.coefficient for trial in trials}) != GRID_SIZE:
        raise ValueError("coefficient trials must use five distinct values")
    if any(trial.status != "complete" for trial in trials):
        return CoefficientSelection(
            model=first.model,
            layer=first.layer,
            normalization=first.normalization,
            sae_type=first.sae_type,
            status="incomplete",
            selected_coefficient=None,
            selected_unit_id=None,
            validation_mean_l0=None,
            validation_mse=None,
            candidate_count=len(trials),
        )
    eligible = [
        trial
        for trial in trials
        if trial.status == "complete" and TARGET_L0_MIN <= trial.validation_mean_l0 <= TARGET_L0_MAX
    ]
    if not eligible:
        return CoefficientSelection(
            model=first.model,
            layer=first.layer,
            normalization=first.normalization,
            sae_type=first.sae_type,
            status="sparsity_unmatched",
            selected_coefficient=None,
            selected_unit_id=None,
            validation_mean_l0=None,
            validation_mse=None,
            candidate_count=len(trials),
        )
    selected = min(eligible, key=lambda trial: (trial.validation_mse, trial.coefficient, trial.unit_id))
    return CoefficientSelection(
        model=selected.model,
        layer=selected.layer,
        normalization=selected.normalization,
        sae_type=selected.sae_type,
        status="selected",
        selected_coefficient=selected.coefficient,
        selected_unit_id=selected.unit_id,
        validation_mean_l0=selected.validation_mean_l0,
        validation_mse=selected.validation_mse,
        candidate_count=len(trials),
    )


def coefficient_trial_from_unit_summary(unit: Mapping[str, Any], summary: Mapping[str, Any]) -> CoefficientTrial:
    """Build a grid trial only from explicit final-step validation fields."""
    if int(summary.get("final_validation_step", -1)) != TUNING_STEPS:
        raise ValueError("tuning unit summary must contain final validation at step 20,000")
    model = unit.get("model")
    normalization = unit.get("normalization_id")
    sae_type = unit.get("sae", {}).get("type")
    if model not in MODELS or not isinstance(normalization, str) or sae_type not in TUNED_SAE_TYPES:
        raise ValueError("unit does not identify a registered tuning cell")
    return CoefficientTrial(
        unit_id=str(unit["id"]),
        model=cast(ModelId, model),
        layer=int(unit["activation"]["layer"]),
        normalization=normalization,
        sae_type=cast(TunedSAEType, sae_type),
        coefficient=float(unit["sae"]["sparsity_coefficient"]),
        steps=TUNING_STEPS,
        validation_mean_l0=float(summary["final_validation_mean_l0"]),
        validation_mse=float(summary["final_validation_mse"]),
    )


def aggregate_tuning_results(
    units: list[dict[str, Any]],
    unit_summaries: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Validate all final grid summaries and reduce 500 trials to 100 selections."""
    unit_map = {str(unit["id"]): unit for unit in units}
    if len(unit_map) != 500 or set(unit_summaries) != set(unit_map):
        missing = sorted(set(unit_map) - set(unit_summaries))
        unexpected = sorted(set(unit_summaries) - set(unit_map))
        raise ValueError(
            f"tuning aggregation requires exactly 500 summaries; missing={len(missing)}, unexpected={len(unexpected)}"
        )
    trials = [
        coefficient_trial_from_unit_summary(unit_map[unit_id], unit_summaries[unit_id]) for unit_id in sorted(unit_map)
    ]
    grouped: dict[CellKey, list[CoefficientTrial]] = {}
    for trial in trials:
        key = (trial.model, trial.layer, trial.normalization, trial.sae_type)
        grouped.setdefault(key, []).append(trial)
    if len(grouped) != 100:
        raise RuntimeError("tuning aggregation must resolve to 100 coefficient-selection cells")
    selections = [select_tuning_coefficient(grouped[key]) for key in sorted(grouped)]
    return {
        "schema_version": TUNING_RESULTS_SCHEMA,
        "candidate_count": len(trials),
        "selection_count": len(selections),
        "unmatched_count": sum(selection.status == "sparsity_unmatched" for selection in selections),
        "incomplete_count": sum(selection.status == "incomplete" for selection in selections),
        "candidates": [trial.as_dict() for trial in trials],
        "selections": [selection.as_dict() for selection in selections],
    }


# ---------------------------------------------------------------------------
# Stages 2 and 3: trials, selection, response curves
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SparsityTrial:
    """One completed 20k-update trial of the adaptive search, for any registered layer."""

    unit_id: str
    model: ModelId
    layer: int
    normalization: str
    sae_type: TunedSAEType
    coefficient: float
    initial_l0: int | None
    validation_mean_l0: float
    validation_mse: float
    source: str

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _registered_identity(row: Mapping[str, Any], what: str) -> tuple[ModelId, TunedSAEType]:
    model = row.get("model")
    sae_type = row.get("sae_type")
    if model not in MODELS or sae_type not in TUNED_SAE_TYPES:
        raise ValueError(f"{what} has an unregistered model or SAE type")
    return cast(ModelId, model), cast(TunedSAEType, sae_type)


def baseline_trials(
    candidate_rows: Iterable[Mapping[str, Any]],
    *,
    layers: tuple[int, ...],
) -> list[SparsityTrial]:
    """Recover the grid trials of ``layers`` (grid ``candidates`` rows) as adaptive-search trials.

    Grid JumpReLU trials ran at ``jumprelu_initial_l0 = 100``.
    """
    expected = tuned_cells(layers)
    trials: list[SparsityTrial] = []
    for row in candidate_rows:
        layer = int(row["layer"])
        if layer not in layers:
            continue
        model, sae_type = _registered_identity(row, "baseline row")
        trials.append(
            SparsityTrial(
                unit_id=str(row["unit_id"]),
                model=model,
                layer=layer,
                normalization=str(row["normalization"]),
                sae_type=sae_type,
                coefficient=float(row["coefficient"]),
                initial_l0=GRID_JUMPRELU_INITIAL_L0 if sae_type == "jumprelu" else None,
                validation_mean_l0=float(row["validation_mean_l0"]),
                validation_mse=float(row["validation_mse"]),
                source="baseline",
            )
        )
    covered = {(trial.model, trial.layer, trial.normalization, trial.sae_type) for trial in trials}
    if covered != expected:
        missing = sorted(expected - covered)
        raise ValueError(f"baseline trials do not cover the registered cells: missing={missing}")
    expected_count = len(layers) * 100
    if len(trials) != expected_count:
        raise ValueError(f"expected {expected_count} grid trials, found {len(trials)}")
    return trials


def trials_from_rows(
    rows: Iterable[Mapping[str, Any]],
    *,
    default_layer: int | None = None,
) -> list[SparsityTrial]:
    """Load persisted trial rows (``SparsityTrial.as_dict`` records) with strict identities.

    Rows without a ``layer`` (the layer-14 search recorded none) take ``default_layer``.
    """
    trials: list[SparsityTrial] = []
    for row in rows:
        model, sae_type = _registered_identity(row, "trial row")
        raw_layer = row.get("layer", default_layer)
        if raw_layer is None:
            raise ValueError("trial row requires an explicit layer or default_layer")
        trials.append(
            SparsityTrial(
                unit_id=str(row["unit_id"]),
                model=model,
                layer=int(raw_layer),
                normalization=str(row["normalization"]),
                sae_type=sae_type,
                coefficient=float(row["coefficient"]),
                initial_l0=None if row.get("initial_l0") in (None, "") else int(row["initial_l0"]),
                validation_mean_l0=float(row["validation_mean_l0"]),
                validation_mse=float(row["validation_mse"]),
                source=str(row["source"]),
            )
        )
    return trials


def trial_from_summary(unit: Mapping[str, Any], summary: Mapping[str, Any]) -> SparsityTrial:
    """Create one trial from a proposed unit and its explicit final 20k held-out validation."""
    if int(summary.get("final_validation_step", -1)) != TUNING_STEPS:
        raise ValueError("autotune summary must contain final validation at step 20,000")
    return SparsityTrial(
        unit_id=str(unit["id"]),
        model=unit["model"],
        layer=int(unit["activation"]["layer"]),
        normalization=str(unit["normalization_id"]),
        sae_type=unit["sae"]["type"],
        coefficient=float(unit["sae"]["sparsity_coefficient"]),
        initial_l0=unit["sae"].get("jumprelu_initial_l0"),
        validation_mean_l0=float(summary["final_validation_mean_l0"]),
        validation_mse=float(summary["final_validation_mse"]),
        source=str(unit["source"]),
    )


def _group_by_cell(
    trials: Iterable[SparsityTrial], *, layers: Sequence[int] | None
) -> dict[CellKey, list[SparsityTrial]]:
    grouped: dict[CellKey, list[SparsityTrial]] = {}
    for trial in trials:
        if layers is None or trial.layer in layers:
            grouped.setdefault((trial.model, trial.layer, trial.normalization, trial.sae_type), []).append(trial)
    return grouped


def select_cells(trials: Iterable[SparsityTrial], *, layers: tuple[int, ...]) -> list[dict[str, Any]]:
    """Select, for every tuned cell on ``layers``, the minimum-MSE trial inside the target interval.

    Ties on MSE go to the lower trial ID. A cell with no trial inside the target is
    ``sparsity_unmatched``. Trials on other layers are ignored; every cell must have a trial.
    """
    expected = tuned_cells(layers)
    grouped = _group_by_cell(trials, layers=layers)
    if set(grouped) != expected:
        missing = sorted(expected - set(grouped))
        raise ValueError(f"trials do not cover all registered cells: missing={missing}")
    selections: list[dict[str, Any]] = []
    for key in sorted(grouped):
        candidates = grouped[key]
        eligible = [trial for trial in candidates if TARGET_L0_MIN <= trial.validation_mean_l0 <= TARGET_L0_MAX]
        selected = min(eligible, key=lambda trial: (trial.validation_mse, trial.unit_id)) if eligible else None
        selections.append(
            {
                "model": key[0],
                "layer": key[1],
                "normalization": key[2],
                "sae_type": key[3],
                "status": "selected" if selected is not None else "sparsity_unmatched",
                "candidate_count": len(candidates),
                "selected_unit_id": None if selected is None else selected.unit_id,
                "selected_coefficient": None if selected is None else selected.coefficient,
                "selected_initial_l0": None if selected is None else selected.initial_l0,
                "validation_mean_l0": None if selected is None else selected.validation_mean_l0,
                "validation_mse": None if selected is None else selected.validation_mse,
            }
        )
    return selections


def response_points(trials: Iterable[SparsityTrial]) -> list[tuple[float, float]]:
    """(search value, median validation L0) per distinct search value, sorted by search value.

    The search value is the coefficient for L1 and the initial-L0 target for JumpReLU.
    """
    by_x: dict[float, list[float]] = {}
    for trial in trials:
        x = trial.coefficient if trial.sae_type == "vanilla_l1" else float(trial.initial_l0 or 0)
        if x > 0:
            by_x.setdefault(x, []).append(trial.validation_mean_l0)
    return sorted((x, statistics.median(values)) for x, values in by_x.items())


def monotone_points(points: list[tuple[float, float]], *, increasing: bool) -> list[tuple[float, float]]:
    """Fit a monotone log-response with the pool-adjacent-violators algorithm."""
    blocks: list[dict[str, float | int]] = []
    for index, (_, response) in enumerate(points):
        blocks.append(
            {
                "start": index,
                "end": index,
                "weight": 1.0,
                "value": math.log(response),
            }
        )
        while len(blocks) >= 2:
            left, right = blocks[-2:]
            violates = (
                float(left["value"]) > float(right["value"])
                if increasing
                else float(left["value"]) < float(right["value"])
            )
            if not violates:
                break
            weight = float(left["weight"]) + float(right["weight"])
            value = (
                float(left["value"]) * float(left["weight"]) + float(right["value"]) * float(right["weight"])
            ) / weight
            blocks[-2:] = [
                {
                    "start": int(left["start"]),
                    "end": int(right["end"]),
                    "weight": weight,
                    "value": value,
                }
            ]
    fitted = [0.0] * len(points)
    for block in blocks:
        for index in range(int(block["start"]), int(block["end"]) + 1):
            fitted[index] = math.exp(float(block["value"]))
    return [(point[0], response) for point, response in zip(points, fitted, strict=True)]


def predict_target(
    points: list[tuple[float, float]],
    *,
    increasing: bool,
    target_l0: float = TARGET_L0_CENTER,
) -> float:
    """Search value whose monotone log-log response reaches ``target_l0``.

    Interpolates between the first bracketing pair of fitted points; without a bracket,
    extrapolates from the end nearest the target with slope magnitude at least 0.25.
    """
    if len(points) < 2:
        raise ValueError("response interpolation requires at least two distinct search values")
    if target_l0 <= 0:
        raise ValueError("target_l0 must be positive")
    points = monotone_points(points, increasing=increasing)
    pair: tuple[tuple[float, float], tuple[float, float]] | None = None
    for left, right in zip(points, points[1:], strict=False):
        if (left[1] - target_l0) * (right[1] - target_l0) <= 0:
            pair = (left, right)
            break
    if pair is None:
        responses = [point[1] for point in points]
        if max(responses) < target_l0:
            anchor_index = len(points) - 1 if increasing else 0
        else:
            anchor_index = 0 if increasing else len(points) - 1
        neighbor_index = 1 if anchor_index == 0 else anchor_index - 1
        anchor = points[anchor_index]
        neighbor = points[neighbor_index]
        raw_slope = (math.log(anchor[1]) - math.log(neighbor[1])) / (math.log(anchor[0]) - math.log(neighbor[0]))
        slope = max(raw_slope, 0.25) if increasing else min(raw_slope, -0.25)
        return math.exp(math.log(anchor[0]) + (math.log(target_l0) - math.log(anchor[1])) / slope)
    (x1, y1), (x2, y2) = pair
    if x1 == x2 or y1 <= 0 or y2 <= 0 or math.isclose(y1, y2, rel_tol=1e-4):
        return math.sqrt(x1 * x2)
    slope = (math.log(y2) - math.log(y1)) / (math.log(x2) - math.log(x1))
    return math.exp(math.log(x1) + (math.log(target_l0) - math.log(y1)) / slope)


def bounded_coefficient(value: float) -> float:
    """Clamp an L1 coefficient to ``[VANILLA_COEFFICIENT_MIN, VANILLA_COEFFICIENT_MAX]``."""
    return min(VANILLA_COEFFICIENT_MAX, max(VANILLA_COEFFICIENT_MIN, value))


def bounded_initial_l0(value: float) -> int:
    """Round a JumpReLU initial-L0 target to a multiple of 8 inside its registered bounds."""
    rounded = int(round(value / 8.0) * 8)
    return min(
        JUMPRELU_INITIAL_L0_MAX,
        max(JUMPRELU_INITIAL_L0_MIN, rounded),
    )


def bounded_coefficient_pair(predicted: float) -> tuple[float, float]:
    """Two distinct bounded coefficients at 0.9x and 1.1x the prediction."""
    values = (
        bounded_coefficient(predicted * 0.9),
        bounded_coefficient(predicted * 1.1),
    )
    if not math.isclose(values[0], values[1], rel_tol=1e-9):
        return values
    value = values[0]
    alternative = value / 2 if value == VANILLA_COEFFICIENT_MAX else value * 2
    alternative = bounded_coefficient(alternative)
    ordered = sorted((value, alternative))
    return ordered[0], ordered[1]


def bounded_initial_l0_pair(predicted: float) -> tuple[int, int]:
    """Two distinct bounded initial-L0 targets at 0.9x and 1.1x the prediction."""
    values = bounded_initial_l0(predicted * 0.9), bounded_initial_l0(predicted * 1.1)
    if values[0] != values[1]:
        return values
    value = values[0]
    alternative = bounded_initial_l0(value / 2 if value == JUMPRELU_INITIAL_L0_MAX else value * 2)
    ordered = sorted((value, alternative))
    return ordered[0], ordered[1]


# ---------------------------------------------------------------------------
# Stage 2: layer-14 adaptive search
# ---------------------------------------------------------------------------


def _layer14_unit(
    *,
    unit_id: str,
    model: ModelId,
    normalization_id: str,
    sae_type: TunedSAEType,
    coefficient: float,
    initial_l0: int | None,
    source: str,
) -> dict[str, Any]:
    body = short_trial_config(
        layer=REFERENCE_LAYER,
        normalization_id=normalization_id,
        sae_type=sae_type,
        coefficient=coefficient,
        initial_l0=initial_l0,
    )
    return {
        "id": unit_id,
        "model": model,
        "normalization_id": normalization_id,
        "search_parameter": "sparsity_coefficient" if sae_type == "vanilla_l1" else "jumprelu_initial_l0",
        "search_value": coefficient if sae_type == "vanilla_l1" else initial_l0,
        "source": source,
        **body,
    }


def build_layer14_round1_units() -> list[dict[str, Any]]:
    """Build exactly 64 response-informed layer-14 candidates for the first adaptive round."""
    units: list[dict[str, Any]] = []
    for model in MODELS:
        for normalization_id, _ in NORMALIZATIONS:
            center = LAYER14_VANILLA_CENTERS[model][normalization_id]
            for index, multiplier in enumerate(LAYER14_VANILLA_MULTIPLIERS):
                coefficient = center * multiplier
                units.append(
                    _layer14_unit(
                        unit_id=f"{model}__layer_14__{normalization_id}__vanilla_l1__autotune_r1_{index:02d}",
                        model=model,
                        normalization_id=normalization_id,
                        sae_type="vanilla_l1",
                        coefficient=coefficient,
                        initial_l0=None,
                        source="round1",
                    )
                )
            for index, initial_l0 in enumerate(LAYER14_JUMPRELU_INITIAL_L0[model][normalization_id]):
                coefficient = LAYER14_JUMPRELU_CONFIRMATION_COEFFICIENTS.get(
                    (model, normalization_id), JUMPRELU_DEFAULT_COEFFICIENT
                )
                units.append(
                    _layer14_unit(
                        unit_id=f"{model}__layer_14__{normalization_id}__jumprelu__autotune_r1_{index:02d}",
                        model=model,
                        normalization_id=normalization_id,
                        sae_type="jumprelu",
                        coefficient=coefficient,
                        initial_l0=initial_l0,
                        source="round1",
                    )
                )
    if len(units) != 64 or len({str(unit["id"]) for unit in units}) != 64:
        raise RuntimeError("layer-14 autotune Round 1 must contain 64 unique candidates")
    return units


def _check_round(round_number: int) -> None:
    if round_number < 2:
        raise ValueError("adaptive proposal rounds must be at least 2")


def propose_layer14_round_units(trials: list[SparsityTrial], *, round_number: int) -> list[dict[str, Any]]:
    """Propose two adaptive layer-14 candidates for every still-unmatched cell."""
    _check_round(round_number)
    layers = (REFERENCE_LAYER,)
    selections = select_cells(trials, layers=layers)
    grouped = _group_by_cell(trials, layers=layers)
    units: list[dict[str, Any]] = []
    for selection in selections:
        if selection["status"] == "selected":
            continue
        key = cast(CellKey, (selection["model"], selection["layer"], selection["normalization"], selection["sae_type"]))
        is_jumprelu = key[3] == "jumprelu"
        predicted = predict_target(response_points(grouped[key]), increasing=is_jumprelu)
        search_values: tuple[float, float] | tuple[int, int] = (
            bounded_initial_l0_pair(predicted) if is_jumprelu else bounded_coefficient_pair(predicted)
        )
        for index, search_value in enumerate(search_values):
            if key[3] == "vanilla_l1":
                coefficient = float(search_value)
                initial_l0 = None
            else:
                coefficient = JUMPRELU_DEFAULT_COEFFICIENT
                initial_l0 = int(search_value)
            units.append(
                _layer14_unit(
                    unit_id=f"{key[0]}__layer_14__{key[2]}__{key[3]}__autotune_r{round_number}_{index:02d}",
                    model=key[0],
                    normalization_id=key[2],
                    sae_type=key[3],
                    coefficient=coefficient,
                    initial_l0=initial_l0,
                    source=f"round{round_number}",
                )
            )
    return units


def propose_layer14_target_grid_units(
    trials: list[SparsityTrial],
    *,
    round_number: int,
    target_l0_values: tuple[float, ...] = LAYER14_TARGET_GRID,
) -> list[dict[str, Any]]:
    """Propose a denser final-round layer-14 grid spanning the accepted L0 interval."""
    _check_round(round_number)
    if not target_l0_values or len(set(target_l0_values)) != len(target_l0_values):
        raise ValueError("target_l0_values must be non-empty and unique")
    if any(not TARGET_L0_MIN <= value <= TARGET_L0_MAX for value in target_l0_values):
        raise ValueError("target_l0_values must lie inside the accepted interval")
    layers = (REFERENCE_LAYER,)
    selections = select_cells(trials, layers=layers)
    grouped = _group_by_cell(trials, layers=layers)
    units: list[dict[str, Any]] = []
    for selection in selections:
        if selection["status"] == "selected":
            continue
        key = cast(CellKey, (selection["model"], selection["layer"], selection["normalization"], selection["sae_type"]))
        is_jumprelu = key[3] == "jumprelu"
        points = response_points(grouped[key])
        raw_values = [predict_target(points, increasing=is_jumprelu, target_l0=target) for target in target_l0_values]
        search_values: list[float | int] = []
        for value in raw_values:
            bounded: float | int = bounded_initial_l0(value) if is_jumprelu else bounded_coefficient(value)
            if bounded not in search_values:
                search_values.append(bounded)
        for index, search_value in enumerate(search_values):
            units.append(
                _layer14_unit(
                    unit_id=f"{key[0]}__layer_14__{key[2]}__{key[3]}__autotune_r{round_number}_{index:02d}",
                    model=key[0],
                    normalization_id=key[2],
                    sae_type=key[3],
                    coefficient=(JUMPRELU_DEFAULT_COEFFICIENT if is_jumprelu else float(search_value)),
                    initial_l0=int(search_value) if is_jumprelu else None,
                    source=f"round{round_number}",
                )
            )
    return units


# ---------------------------------------------------------------------------
# Stage 3: layers 2, 8, 20 and 26
# ---------------------------------------------------------------------------

ReferenceKey = tuple[ModelId, str, TunedSAEType]


def _check_remaining_layers(layers: tuple[int, ...]) -> None:
    tuned_cells(layers, allowed_layers=REMAINING_LAYERS)


def _remaining_unit(
    *,
    key: CellKey,
    round_number: int,
    proposal_slot: int,
    target_l0: float | None,
    search_value: float | int,
) -> dict[str, Any]:
    model, layer, normalization_id, sae_type = key
    is_jumprelu = sae_type == "jumprelu"
    body = short_trial_config(
        layer=layer,
        normalization_id=normalization_id,
        sae_type=sae_type,
        coefficient=JUMPRELU_DEFAULT_COEFFICIENT if is_jumprelu else float(search_value),
        initial_l0=int(search_value) if is_jumprelu else None,
    )
    return {
        "id": (
            f"{model}__layer_{layer:02d}__{normalization_id}__{sae_type}__remaining_r{round_number}_{proposal_slot:02d}"
        ),
        "model": model,
        "layer": layer,
        "normalization_id": normalization_id,
        "sae_type": sae_type,
        "proposal_slot": proposal_slot,
        "target_l0": target_l0,
        "search_parameter": "jumprelu_initial_l0" if is_jumprelu else "sparsity_coefficient",
        "search_value": search_value,
        "source": f"remaining_round{round_number}",
        **body,
    }


def _normalized_reference_points(trials: list[SparsityTrial]) -> list[tuple[float, float]]:
    anchors = [trial.validation_mean_l0 for trial in trials if trial.initial_l0 == GRID_JUMPRELU_INITIAL_L0]
    if not anchors:
        raise ValueError("JumpReLU reference curve requires an initial_l0=100 anchor")
    anchor = statistics.median(anchors)
    normalized = [dataclasses.replace(trial, validation_mean_l0=trial.validation_mean_l0 / anchor) for trial in trials]
    return response_points(normalized)


def _pooled_reference_points(
    reference_grouped: dict[ReferenceKey, list[SparsityTrial]],
    *,
    model: ModelId,
) -> list[tuple[float, float]]:
    pooled: dict[float, list[float]] = {}
    for (reference_model, _, sae_type), trials in reference_grouped.items():
        if reference_model != model or sae_type != "jumprelu":
            continue
        points = _normalized_reference_points(trials)
        if len(points) < 2:
            continue
        for x, response_ratio in points:
            pooled.setdefault(x, []).append(response_ratio)
    points = sorted((x, statistics.median(values)) for x, values in pooled.items())
    if len(points) < 2:
        raise ValueError(f"model {model} has no usable pooled JumpReLU reference curve")
    return points


def _same_value(left: float | int, right: float | int, *, is_jumprelu: bool) -> bool:
    return int(left) == int(right) if is_jumprelu else math.isclose(float(left), float(right), rel_tol=1e-9)


def _bounded(value: float, *, is_jumprelu: bool) -> float | int:
    return bounded_initial_l0(value) if is_jumprelu else bounded_coefficient(value)


def _distinct_values(
    predicted: Sequence[tuple[float, float | None]],
    *,
    is_jumprelu: bool,
    tried: list[float | int],
    count: int,
) -> list[tuple[float | int, float | None]]:
    values: list[tuple[float | int, float | None]] = []

    def add(raw_value: float, target: float | None) -> None:
        value = _bounded(raw_value, is_jumprelu=is_jumprelu)
        if any(_same_value(value, prior, is_jumprelu=is_jumprelu) for prior in tried):
            return
        if any(_same_value(value, prior[0], is_jumprelu=is_jumprelu) for prior in values):
            return
        values.append((value, target))

    for raw_value, target in predicted:
        add(raw_value, target)
    center = statistics.median(raw_value for raw_value, _ in predicted)
    for multiplier in (0.8, 1.25, 0.64, 1.5625, 0.5, 2.0, 0.35, 2.8, 0.25, 4.0):
        if len(values) >= count:
            break
        add(center * multiplier, None)
    for power in range(1, 25):
        if len(values) >= count:
            break
        add(center * 2.0 ** (-power), None)
        if len(values) >= count:
            break
        add(center * 2.0**power, None)
    if len(values) < count:
        raise ValueError("unable to produce enough distinct bounded search values")
    return values[:count]


def _tried_values(cell_trials: list[SparsityTrial], *, is_jumprelu: bool) -> list[float | int]:
    return [trial.coefficient if not is_jumprelu else int(trial.initial_l0 or 0) for trial in cell_trials]


def propose_remaining_initial_units(
    baseline: list[SparsityTrial],
    reference: list[SparsityTrial],
    *,
    layers: tuple[int, ...] = REMAINING_LAYERS,
    target_l0_values: tuple[float, ...] = REMAINING_TARGET_GRID,
) -> list[dict[str, Any]]:
    """Seed unmatched cells from local L1 and anchored JumpReLU responses.

    ``baseline`` holds the grid trials of ``layers``; ``reference`` the layer-14 trials whose
    JumpReLU initial-L0 response, divided by its ``initial_l0 = 100`` anchor, is rescaled by
    each cell's local grid L0.
    """
    _check_remaining_layers(layers)
    if len(target_l0_values) < 2 or len(set(target_l0_values)) != len(target_l0_values):
        raise ValueError("target_l0_values must contain at least two unique values")
    if any(not TARGET_L0_MIN <= value <= TARGET_L0_MAX for value in target_l0_values):
        raise ValueError("target_l0_values must lie inside the accepted interval")
    selections = select_cells(baseline, layers=layers)
    grouped = _group_by_cell(baseline, layers=None)
    reference_grouped: dict[ReferenceKey, list[SparsityTrial]] = {}
    for trial in reference:
        if trial.layer == REFERENCE_LAYER:
            reference_grouped.setdefault((trial.model, trial.normalization, trial.sae_type), []).append(trial)
    units: list[dict[str, Any]] = []
    for selection in selections:
        if selection["status"] == "selected":
            continue
        key = cast(CellKey, (selection["model"], selection["layer"], selection["normalization"], selection["sae_type"]))
        cell_trials = grouped[key]
        is_jumprelu = key[3] == "jumprelu"
        tried = _tried_values(cell_trials, is_jumprelu=is_jumprelu)
        if is_jumprelu:
            reference_trials = reference_grouped[(key[0], key[2], key[3])]
            reference_points = _normalized_reference_points(reference_trials)
            if len(reference_points) < 2:
                reference_points = _pooled_reference_points(reference_grouped, model=key[0])
            local_anchor = statistics.median(trial.validation_mean_l0 for trial in cell_trials)
            predicted = [
                (
                    predict_target(
                        reference_points,
                        increasing=True,
                        target_l0=target_l0 / local_anchor,
                    ),
                    target_l0,
                )
                for target_l0 in target_l0_values
            ]
        else:
            points = response_points(cell_trials)
            predicted = [
                (predict_target(points, increasing=False, target_l0=target_l0), target_l0)
                for target_l0 in target_l0_values
            ]
        search_values = _distinct_values(
            predicted,
            is_jumprelu=is_jumprelu,
            tried=tried,
            count=len(target_l0_values),
        )
        for proposal_slot, (search_value, target_l0) in enumerate(search_values):
            units.append(
                _remaining_unit(
                    key=key,
                    round_number=1,
                    proposal_slot=proposal_slot,
                    target_l0=target_l0,
                    search_value=search_value,
                )
            )
    if len({str(unit["id"]) for unit in units}) != len(units):
        raise RuntimeError("initial multi-layer proposal contains duplicate unit IDs")
    return units


def propose_remaining_target_grid_units(
    trials: list[SparsityTrial],
    *,
    round_number: int,
    layers: tuple[int, ...] = REMAINING_LAYERS,
    target_l0_values: tuple[float, ...] = REMAINING_TARGET_GRID,
) -> list[dict[str, Any]]:
    """Propose a response-informed target grid for every still-unmatched cell on ``layers``."""
    _check_round(round_number)
    _check_remaining_layers(layers)
    if not target_l0_values or len(set(target_l0_values)) != len(target_l0_values):
        raise ValueError("target_l0_values must be non-empty and unique")
    selections = select_cells(trials, layers=layers)
    grouped = _group_by_cell(trials, layers=layers)
    units: list[dict[str, Any]] = []
    for selection in selections:
        if selection["status"] == "selected":
            continue
        key = cast(CellKey, (selection["model"], selection["layer"], selection["normalization"], selection["sae_type"]))
        is_jumprelu = key[3] == "jumprelu"
        cell_trials = grouped[key]
        points = response_points(cell_trials)
        tried = _tried_values(cell_trials, is_jumprelu=is_jumprelu)
        predicted = [
            (predict_target(points, increasing=is_jumprelu, target_l0=target_l0), target_l0)
            for target_l0 in target_l0_values
        ]
        search_values = _distinct_values(
            predicted,
            is_jumprelu=is_jumprelu,
            tried=tried,
            count=len(target_l0_values),
        )
        for proposal_slot, (search_value, target_l0) in enumerate(search_values):
            units.append(
                _remaining_unit(
                    key=key,
                    round_number=round_number,
                    proposal_slot=proposal_slot,
                    target_l0=target_l0,
                    search_value=search_value,
                )
            )
    if len({str(unit["id"]) for unit in units}) != len(units):
        raise RuntimeError("adaptive multi-layer proposal contains duplicate unit IDs")
    return units
