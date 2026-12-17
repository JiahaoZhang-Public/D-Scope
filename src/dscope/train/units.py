"""The paper's SAE unit matrix: unit IDs, the 150 formal training units and their training jobs.

Training layer. The paper trains one SAE per model, layer, input setting (activation normalization)
and SAE family: 2 models x 5 layers x 5 input settings x 3 families = 150 dictionaries (App. B,
Tab. 3). A unit is identified by ``<model>__layer_<NN>__<normalization>__<family>``, for example
``sana_sprint_0.6b__layer_14__mean_center_mean__vanilla_l1``; the IDs are also the unit names of
the released checkpoints and must not change.

TopK units use the fixed ``k = 64``. The L1 (``vanilla_l1``) and JumpReLU units take their
sparsity coefficient, and JumpReLU its initial-L0 target, from the matched-sparsity search in
:mod:`dscope.train.sparsity_search`. :func:`build_formal_units` turns the selected values of the
100 tuned cells into the 150 formal unit configs, and :func:`expand_protocol` groups them into the
shared-forward jobs that ``dscope train multi`` runs.

The formal units are built from the selected ``jumprelu_initial_l0`` of each JumpReLU cell. The
coefficient grid of the first tuning stage ran every JumpReLU trial at ``jumprelu_initial_l0 =
100``; that value is kept only where the search selected a grid trial, and is not a default of the
formal units.
"""

from __future__ import annotations

import copy
import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

from dscope.config import load_config, save_config
from dscope.hub.digest import sha256_file
from dscope.sae.base import SAEType

ModelId = Literal["sana_sprint_0.6b", "nitro_1_pixart_0.6b"]
TunedSAEType = Literal["vanilla_l1", "jumprelu"]
CellKey = tuple[ModelId, int, str, TunedSAEType]

MODELS: tuple[ModelId, ...] = ("sana_sprint_0.6b", "nitro_1_pixart_0.6b")
LAYERS = (2, 8, 14, 20, 26)
NORMALIZATIONS: tuple[tuple[str, dict[str, Any]], ...] = (
    ("none", {"type": "none"}),
    ("mean_center_mean", {"type": "mean_center", "center": "mean"}),
    (
        "mean_center_geometric_median",
        {"type": "mean_center", "center": "geometric_median"},
    ),
    ("layernorm_sqrt_d", {"type": "layernorm_sqrt_d"}),
    ("rms", {"type": "rms"}),
)
TUNED_SAE_TYPES: tuple[TunedSAEType, ...] = ("vanilla_l1", "jumprelu")
SAE_TYPES: tuple[SAEType, ...] = ("vanilla_l1", "topk", "jumprelu")

# Registered held-out validation mean-L0 interval of the matched-sparsity search.
TARGET_L0_MIN = 64.0
TARGET_L0_MAX = 100.0

FORMAL_UNIT_COUNT = len(MODELS) * len(LAYERS) * len(NORMALIZATIONS) * len(SAE_TYPES)
UNITS_FILE_SCHEMA = "dscope-dictionary-units.v1"
EXPANSION_MANIFEST_SCHEMA = "dscope-dictionary-expansion.v1"


def tuning_unit_id(
    model: ModelId,
    layer: int,
    normalization: str,
    sae_type: TunedSAEType,
    coefficient_index: int,
) -> str:
    """Return a stable coefficient-grid trial ID without embedding float formatting."""
    return f"{model}__layer_{layer:02d}__{normalization}__{sae_type}__coef_{coefficient_index:02d}"


def full_unit_id(model: ModelId, layer: int, normalization: str, sae_type: SAEType) -> str:
    """Return a stable formal-training unit ID."""
    return f"{model}__layer_{layer:02d}__{normalization}__{sae_type}"


def matrix_unit_ids(*, models: Sequence[ModelId] = MODELS, layers: Sequence[int] = LAYERS) -> list[str]:
    """Formal unit IDs in matrix order: model, layer, normalization, family."""
    return [
        full_unit_id(model, layer, normalization_id, sae_type)
        for model in models
        for layer in layers
        for normalization_id, _ in NORMALIZATIONS
        for sae_type in SAE_TYPES
    ]


def normalization_config(normalization_id: str) -> dict[str, Any]:
    """Return a fresh copy of one registered normalization config."""
    return dict(dict(NORMALIZATIONS)[normalization_id])


def tuned_cells(layers: tuple[int, ...], *, allowed_layers: tuple[int, ...] = LAYERS) -> set[CellKey]:
    """Every model/layer/normalization cell of the two tuned SAE families on unique allowed layers."""
    if not layers or len(set(layers)) != len(layers):
        raise ValueError("layers must be non-empty and unique")
    if any(layer not in allowed_layers for layer in layers):
        raise ValueError(f"layers must be drawn from {allowed_layers}")
    return {
        (model, layer, normalization, sae_type)
        for model in MODELS
        for layer in layers
        for normalization, _ in NORMALIZATIONS
        for sae_type in TUNED_SAE_TYPES
    }


def core_unit_config(unit: Mapping[str, Any]) -> dict[str, Any]:
    """Strip matrix-only identity fields for the core multi-SAE config contract."""
    required = {"id", "activation", "normalization", "sae", "training", "checkpoint"}
    missing = sorted(required - set(unit))
    if missing:
        raise ValueError(f"unit is missing core fields: {', '.join(missing)}")
    return {key: unit[key] for key in ("id", "activation", "normalization", "sae", "training", "checkpoint")}


def formal_unit(
    *,
    model: ModelId,
    layer: int,
    normalization_id: str,
    sae_type: SAEType,
    sparsity_coefficient: float = 0.0,
    jumprelu_initial_l0: int | None = None,
) -> dict[str, Any]:
    """Return one formal 100k-update training unit, with its matrix identity fields."""
    return {
        "id": full_unit_id(model, layer, normalization_id, sae_type),
        "model": model,
        "activation": {"layer": layer, "hook": "block_output"},
        "normalization_id": normalization_id,
        "normalization": normalization_config(normalization_id),
        "sae": {
            "type": sae_type,
            "expansion_factor": 16,
            "top_k": 64,
            "auxk_coef": 1.0 / 32.0 if sae_type == "topk" else 0.0,
            "sparsity_coefficient": sparsity_coefficient,
            "decoder_unit_norm": True,
            "examples_until_dead": 256_000,
            "jumprelu_initial_l0": jumprelu_initial_l0,
            "jumprelu_threshold_calibration_tokens": 4096,
        },
        "training": {
            "steps": 100_000,
            "batch_size_tokens": 4096,
            "lr": 1e-4,
            "seed": 0,
            "compute_dtype": "bf16",
            "optimizer_fused": True,
            "sparsity_warmup_steps": 10_000,
        },
        "checkpoint": {
            "every_steps": 10_000,
            "keep_optimizer": True,
            "best_keep_optimizer": False,
            "save_final": True,
            "save_best": True,
        },
    }


def selection_from_row(row: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize one selected-cell row (a YAML/JSON mapping or a CSV row of strings).

    Numeric fields are converted with ``int``/``float``; an empty or missing
    ``selected_initial_l0`` becomes ``None``. Optional ``candidate_count`` and
    ``selected_unit_id`` are kept when present.
    """

    def optional_int(value: Any) -> int | None:
        return None if value in (None, "") else int(value)

    def optional_float(value: Any) -> float | None:
        return None if value in (None, "") else float(value)

    selection: dict[str, Any] = {
        "model": str(row.get("model")),
        "layer": int(row.get("layer", -1)),
        "normalization": str(row.get("normalization")),
        "sae_type": str(row.get("sae_type")),
        "status": str(row.get("status")),
        "selected_coefficient": optional_float(row.get("selected_coefficient")),
        "selected_initial_l0": optional_int(row.get("selected_initial_l0")),
        "validation_mean_l0": optional_float(row.get("validation_mean_l0")),
        "validation_mse": optional_float(row.get("validation_mse")),
    }
    if row.get("candidate_count") not in (None, ""):
        selection["candidate_count"] = int(row["candidate_count"])
    if row.get("selected_unit_id") not in (None, ""):
        selection["selected_unit_id"] = str(row["selected_unit_id"])
    return selection


def _check_layers(layers: Sequence[int]) -> tuple[int, ...]:
    resolved = tuple(int(layer) for layer in layers)
    if not resolved or len(set(resolved)) != len(resolved) or any(layer not in LAYERS for layer in resolved):
        raise ValueError(f"layers must be unique values drawn from {LAYERS}")
    return tuple(layer for layer in LAYERS if layer in resolved)


def build_formal_units(
    selections: Iterable[Mapping[str, Any]],
    *,
    model: ModelId | None = None,
    layers: Sequence[int] = LAYERS,
) -> list[dict[str, Any]]:
    """Build the formal matrix from the verified selections of every tuned cell on ``layers``.

    Each selection must be ``selected`` with a positive coefficient and a validation mean L0
    inside ``[TARGET_L0_MIN, TARGET_L0_MAX]``; JumpReLU selections carry a positive
    ``selected_initial_l0`` and L1 selections none. Every tuned cell of both models on
    ``layers`` must be present exactly once. One fixed ``K = 64`` TopK unit is added per
    model/layer/normalization cell. Units are returned in matrix order, optionally for one
    model only.
    """
    if model is not None and model not in MODELS:
        raise ValueError(f"unregistered model: {model}")
    resolved_layers = _check_layers(layers)
    expected = tuned_cells(resolved_layers)
    selection_map: dict[CellKey, Mapping[str, Any]] = {}
    for selection in selections:
        raw_model = selection.get("model")
        raw_sae_type = selection.get("sae_type")
        if raw_model not in MODELS or raw_sae_type not in TUNED_SAE_TYPES:
            raise ValueError("selection has an unregistered model or SAE type")
        key = (
            cast(ModelId, raw_model),
            int(selection.get("layer", -1)),
            str(selection.get("normalization")),
            cast(TunedSAEType, raw_sae_type),
        )
        if key not in expected:
            raise ValueError(f"unregistered selection: {key}")
        if key in selection_map:
            raise ValueError(f"duplicate selection: {key}")
        if selection.get("status") != "selected":
            raise ValueError(f"formal training requires a selected cell: {key}")
        coefficient = float(selection.get("selected_coefficient", 0.0))
        validation_l0 = float(selection.get("validation_mean_l0", -1.0))
        if coefficient <= 0:
            raise ValueError(f"selected coefficient must be positive: {key}")
        if not TARGET_L0_MIN <= validation_l0 <= TARGET_L0_MAX:
            raise ValueError(f"selected validation L0 is outside the registered target: {key}")
        selected_l0 = selection.get("selected_initial_l0")
        if key[3] == "jumprelu" and (selected_l0 is None or int(selected_l0) <= 0):
            raise ValueError(f"JumpReLU selection requires a positive initial L0: {key}")
        if key[3] == "vanilla_l1" and selected_l0 is not None:
            raise ValueError(f"Vanilla L1 selection cannot set an initial L0: {key}")
        selection_map[key] = selection
    if set(selection_map) != expected:
        missing = sorted(expected - set(selection_map))
        raise ValueError(f"formal training requires every tuned-cell selection; missing={missing}")

    models = MODELS if model is None else (model,)
    units: list[dict[str, Any]] = []
    for registered_model in models:
        for layer in resolved_layers:
            for normalization_id, _ in NORMALIZATIONS:
                for sae_type in SAE_TYPES:
                    coefficient = 0.0
                    initial_l0: int | None = None
                    if sae_type != "topk":
                        selection = selection_map[(registered_model, layer, normalization_id, sae_type)]
                        coefficient = float(selection["selected_coefficient"])
                        raw_initial_l0 = selection.get("selected_initial_l0")
                        initial_l0 = None if raw_initial_l0 is None else int(raw_initial_l0)
                    units.append(
                        formal_unit(
                            model=registered_model,
                            layer=layer,
                            normalization_id=normalization_id,
                            sae_type=sae_type,
                            sparsity_coefficient=coefficient,
                            jumprelu_initial_l0=initial_l0,
                        )
                    )
    expected_count = len(models) * len(resolved_layers) * len(NORMALIZATIONS) * len(SAE_TYPES)
    if len(units) != expected_count or len({str(unit["id"]) for unit in units}) != expected_count:
        raise RuntimeError("formal matrix contains an invalid unit count or duplicate IDs")
    return units


# ---------------------------------------------------------------------------
# The committed units file (configs/paper/dictionaries/units.yaml)
# ---------------------------------------------------------------------------

_TUNED_ENTRY_KEYS = {
    "id",
    "sparsity_coefficient",
    "jumprelu_initial_l0",
    "validation_mean_l0",
    "validation_mse",
    "selected_trial",
    "candidate_count",
}


def selections_from_units_file(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Return the 100 tuned-cell selections recorded in a units file.

    The file lists all 150 formal units in matrix order. A TopK entry holds only its ``id``;
    an L1 or JumpReLU entry holds the selected ``sparsity_coefficient`` (and, for JumpReLU,
    ``jumprelu_initial_l0``), the validation mean L0 and MSE of the selected 20k-update trial,
    and optionally that trial's ID (``selected_trial``) and the cell's ``candidate_count``.
    """
    if payload.get("schema_version") != UNITS_FILE_SCHEMA:
        raise ValueError(f"units file must declare schema_version {UNITS_FILE_SCHEMA}")
    entries = payload.get("units")
    if not isinstance(entries, list):
        raise TypeError("units file requires a units list")
    ids = [str(entry.get("id", "")) for entry in entries]
    expected_ids = matrix_unit_ids()
    if ids != expected_ids:
        missing = sorted(set(expected_ids) - set(ids))
        unexpected = sorted(set(ids) - set(expected_ids))
        raise ValueError(
            "units file must list the 150 formal units once each in matrix order; "
            f"missing={missing}, unexpected={unexpected}"
        )
    by_id = dict(zip(ids, entries, strict=True))
    selections: list[dict[str, Any]] = []
    for model in MODELS:
        for layer in LAYERS:
            for normalization_id, _ in NORMALIZATIONS:
                for sae_type in SAE_TYPES:
                    entry = by_id[full_unit_id(model, layer, normalization_id, sae_type)]
                    if sae_type == "topk":
                        if set(entry) != {"id"}:
                            raise ValueError(f"TopK entry {entry['id']} takes no tuned parameters")
                        continue
                    unknown = sorted(set(entry) - _TUNED_ENTRY_KEYS)
                    if unknown:
                        raise ValueError(f"unknown keys in {entry['id']}: {', '.join(unknown)}")
                    row: dict[str, Any] = {
                        "model": model,
                        "layer": layer,
                        "normalization": normalization_id,
                        "sae_type": sae_type,
                        "status": "selected",
                        "selected_coefficient": entry.get("sparsity_coefficient"),
                        "selected_initial_l0": entry.get("jumprelu_initial_l0"),
                        "validation_mean_l0": entry.get("validation_mean_l0"),
                        "validation_mse": entry.get("validation_mse"),
                        "candidate_count": entry.get("candidate_count"),
                        "selected_unit_id": entry.get("selected_trial"),
                    }
                    selections.append(selection_from_row(row))
    return selections


def load_formal_units(units_path: str | Path) -> list[dict[str, Any]]:
    """Build the 150 formal units, in matrix order, from a committed units file."""
    return build_formal_units(selections_from_units_file(load_config(units_path)))


# ---------------------------------------------------------------------------
# Training jobs: the protocol expanded into ``dscope train multi`` configs
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TrainingJob:
    """One shared-forward training job: all formal units of one model on ``layers``."""

    id: str
    model: ModelId
    layers: tuple[int, ...]
    prompt_batch_size: int

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> TrainingJob:
        model = value.get("model")
        if model not in MODELS:
            raise ValueError(f"training job has an unregistered model: {model}")
        job_id = str(value.get("id", "")).strip()
        if not job_id:
            raise ValueError("every training job requires an id")
        layers = _check_layers(list(value.get("layers", [])))
        prompt_batch_size = int(value.get("prompt_batch_size", 0))
        if prompt_batch_size <= 0:
            raise ValueError(f"training job {job_id} requires a positive prompt_batch_size")
        return cls(id=job_id, model=cast(ModelId, model), layers=layers, prompt_batch_size=prompt_batch_size)


@dataclass(frozen=True)
class ExpandedProtocol:
    """The formal units of a protocol and the ``dscope train multi`` config of each job."""

    units: tuple[dict[str, Any], ...]
    jobs: dict[str, dict[str, Any]]
    manifest: dict[str, Any]


def _require_mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping")
    return dict(value)


def expand_protocol(
    protocol_path: str | Path,
    *,
    prompt_path: str | None = None,
    output_root: str = "runs/dictionaries",
) -> ExpandedProtocol:
    """Expand a dictionary protocol into its formal units and one multi-SAE config per job.

    The protocol names its units file (``units``, relative to the protocol) and its
    ``training_jobs``: shared ``activation_pipeline``, ``validation`` and ``logging`` blocks,
    and a list of jobs, each training every formal unit of one model on a set of layers. The
    model, inference and data blocks come from the protocol's ``models`` and
    ``prompt_dataset`` sections. Every formal unit must belong to exactly one job; within a
    job, units keep matrix order.
    """
    protocol_path = Path(protocol_path)
    protocol = load_config(protocol_path)
    units_path = protocol_path.parent / str(protocol["units"])
    units = load_formal_units(units_path)
    expected_count = int(protocol["matrix"]["expected_full_training_units"])
    if len(units) != expected_count:
        raise RuntimeError(f"protocol expects {expected_count} units, the units file builds {len(units)}")

    jobs_config = _require_mapping(protocol["training_jobs"], "training_jobs")
    models = _require_mapping(protocol["models"], "models")
    dataset = _require_mapping(protocol["prompt_dataset"], "prompt_dataset")
    training = _require_mapping(protocol["training"], "training")
    pipeline_base = _require_mapping(jobs_config["activation_pipeline"], "training_jobs.activation_pipeline")
    pipeline_base["normalization_calibration_tokens"] = int(training["normalization_calibration_tokens"])
    pipeline_base["normalization_scope"] = str(training["normalization_scope"])
    units_sha256 = sha256_file(units_path)

    jobs: dict[str, dict[str, Any]] = {}
    assigned: dict[str, str] = {}
    for raw_job in jobs_config["jobs"]:
        job = TrainingJob.from_mapping(raw_job)
        if job.id in jobs:
            raise ValueError(f"duplicate training job id: {job.id}")
        members = [
            core_unit_config(unit)
            for unit in units
            if unit["model"] == job.model and int(unit["activation"]["layer"]) in job.layers
        ]
        for member in members:
            if member["id"] in assigned:
                raise ValueError(f"unit {member['id']} is in jobs {assigned[member['id']]} and {job.id}")
            assigned[member["id"]] = job.id
        model_entry = _require_mapping(models[job.model], f"models.{job.model}")
        jobs[job.id] = {
            "experiment": {
                "name": "sae-dictionaries",
                "job": job.id,
                "model_partition": job.model,
                "layers": list(job.layers),
            },
            "provenance": {
                "units_sha256": units_sha256,
                "prompt_sha256": str(dataset["materialized_sha256"]),
            },
            "data": {
                "prompt_path": prompt_path or str(jobs_config["prompt_path"]),
                "validation_fraction": float(dataset["validation_fraction"]),
                "evaluation_fraction": float(dataset["evaluation_fraction"]),
                "seed": int(dataset["split_seed"]),
            },
            "model": copy.deepcopy(_require_mapping(model_entry["model"], f"models.{job.model}.model")),
            "inference": copy.deepcopy(_require_mapping(model_entry["inference"], f"models.{job.model}.inference")),
            "runtime": {"device": "cuda", "output_dir": f"{output_root}/{job.id}"},
            "activation_pipeline": {**copy.deepcopy(pipeline_base), "prompt_batch_size": job.prompt_batch_size},
            "validation": copy.deepcopy(_require_mapping(jobs_config["validation"], "training_jobs.validation")),
            "logging": copy.deepcopy(_require_mapping(jobs_config["logging"], "training_jobs.logging")),
            "sae_units": members,
            "wandb": {
                **copy.deepcopy(_require_mapping(jobs_config.get("wandb", {}), "training_jobs.wandb")),
                "run_name": f"dictionaries-{job.id}-s0",
            },
        }
    unassigned = [str(unit["id"]) for unit in units if str(unit["id"]) not in assigned]
    if unassigned:
        raise ValueError(f"formal units not covered by any training job: {unassigned}")

    unit_ids = [str(unit["id"]) for unit in units]
    manifest = {
        "schema_version": EXPANSION_MANIFEST_SCHEMA,
        "unit_count": len(unit_ids),
        "unit_ids": unit_ids,
        "unit_ids_sha256": hashlib.sha256(json.dumps(unit_ids, separators=(",", ":")).encode("utf-8")).hexdigest(),
        "units_sha256": units_sha256,
        "jobs": {job_id: [unit["id"] for unit in config["sae_units"]] for job_id, config in jobs.items()},
    }
    return ExpandedProtocol(units=tuple(units), jobs=jobs, manifest=manifest)


def write_expanded_protocol(expanded: ExpandedProtocol, out_dir: str | Path) -> list[Path]:
    """Write ``<job id>.yaml`` per job and ``manifest.json``; refuses a non-empty ``out_dir``."""
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"refusing to write into non-empty directory: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for job_id, config in expanded.jobs.items():
        path = out_dir / f"{job_id}.yaml"
        save_config(config, path)
        written.append(path)
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(expanded.manifest, indent=2) + "\n", encoding="utf-8")
    written.append(manifest_path)
    return written
