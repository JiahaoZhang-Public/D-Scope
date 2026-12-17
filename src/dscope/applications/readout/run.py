"""The readout protocol steps behind ``dscope readout`` and the pooled-score file format.

One function per command, in protocol order:

- ``run_select_text``: freeze the text-selected feature before any image is inspected
- ``run_pool``: top-K pooled SAE scores for every image from saved hidden states
- ``run_image_baseline``: final-image SigLIP text-contrast scores
- ``run_select_discovery``: freeze the discovery feature from human discovery labels
- ``run_evaluate``: held-out AUROC with scene-clustered bootstrap intervals
- ``run_k_sensitivity``: per-K discovery reselection and paired scene bootstrap

Each step reads the protocol config (``load_config``), writes its output file
and returns the record that ``dscope readout`` prints. The two selection
files are write-once. Pooled scores are one safetensors tensor
``pooled_scores`` ``[images, len(ks), features]`` (float32) with the K grid and
the SAE unit ID in the file metadata (``save_pooled_scores``,
``load_pooled_scores``).
"""

from __future__ import annotations

import csv
import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

from dscope.applications.readout.data import (
    DISCOVERY,
    LabelPolicy,
    ReadoutImage,
    load_index,
    load_labels,
    validate_design,
)
from dscope.applications.readout.evaluation import BootstrapConfig, evaluate_readout, k_sensitivity
from dscope.applications.readout.selection import (
    rank_text_contrast,
    select_discovery_feature,
    text_contrast_scores,
)

__all__ = [
    "POOLED_KEY",
    "load_config",
    "load_pooled_scores",
    "run_evaluate",
    "run_image_baseline",
    "run_k_sensitivity",
    "run_pool",
    "run_select_discovery",
    "run_select_text",
    "save_pooled_scores",
]

POOLED_KEY = "pooled_scores"


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a readout protocol config (YAML mapping)."""
    import yaml

    loaded = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise TypeError(f"readout config must be a mapping: {path}")
    return loaded


def _write_frozen_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2)
        handle.write("\n")


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _index(config: Mapping[str, Any], path: str | Path) -> list[ReadoutImage]:
    images = load_index(path)
    validate_design(images, config["design"])
    return images


def _labels(
    config: Mapping[str, Any], path: str | Path, images: Sequence[ReadoutImage], *, discovery_only: bool = False
) -> dict[str, float]:
    required = [image.image_id for image in images if image.split == DISCOVERY] if discovery_only else None
    return load_labels(path, images, LabelPolicy.from_config(config["labels"]), required=required)


def save_pooled_scores(path: str | Path, pooled: Tensor, ks: Sequence[int], unit_id: str) -> None:
    """Write ``[images, len(ks), features]`` pooled scores with their K grid and SAE unit ID."""
    from safetensors.torch import save_file

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    save_file(
        {POOLED_KEY: pooled.float().contiguous()},
        str(path),
        metadata={"k": json.dumps([int(k) for k in ks]), "unit_id": unit_id},
    )


def load_pooled_scores(path: str | Path, *, k: int | None = None) -> tuple[list[int], NDArray[Any]]:
    """Return the K grid and ``[images, len(ks), features]`` scores, or one K's ``[images, 1, features]``."""
    from safetensors import safe_open

    with safe_open(str(path), framework="pt") as handle:  # type: ignore[no-untyped-call, unused-ignore]
        metadata = handle.metadata() or {}
        tensor = handle.get_tensor(POOLED_KEY)
    ks = [int(value) for value in json.loads(metadata["k"])]
    values = tensor.float().numpy()
    if values.ndim != 3 or values.shape[1] != len(ks) or not np.isfinite(values).all():
        raise ValueError("pooled scores must be finite [images, len(ks), features]")
    if k is None:
        return ks, values
    if k not in ks:
        raise ValueError(f"K={k} is not in the pooled score grid {ks}")
    return [k], values[:, [ks.index(k)], :]


def run_select_text(
    *,
    config_path: str | Path,
    catalog: str | Path,
    output: str | Path,
    device: str = "cpu",
    cache_dir: str | None = None,
    local_files_only: bool = False,
) -> dict[str, Any]:
    """Freeze the feature whose visual centroid best matches the positive-minus-negative text contrast.

    ``catalog`` is the feature-index ``manifest.json`` of the configured unit; it
    must use the configured SigLIP encoder, revision and evidence count.
    """
    from dscope.index.index import FeatureIndex
    from dscope.retrieval.text import SiglipTextEncoder

    config = load_config(config_path)
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"text selection is already frozen: {output}")
    spec = config["text_selection"]
    unit_id = str(config["sae"]["unit_id"])
    index = FeatureIndex.load(catalog, expected_unit_id=unit_id)
    encoder_spec = spec["encoder"]
    if (index.encoder_model, index.encoder_revision, index.evidence_count) != (
        encoder_spec["model"],
        encoder_spec["revision"],
        int(spec["evidence_count"]),
    ):
        raise ValueError("text selection requires the registered SigLIP visual index")
    encoder = SiglipTextEncoder(
        model_id=str(encoder_spec["model"]),
        revision=str(encoder_spec["revision"]),
        device=device,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
    )
    scores = text_contrast_scores(
        index.embeddings.numpy(),
        encoder(str(spec["positive_text"])).numpy(),
        encoder(str(spec["negative_text"])).numpy(),
    )
    ranked = rank_text_contrast(scores, index.feature_ids.numpy(), top=int(spec.get("diagnostic_top", 10)))
    result = {
        "unit_id": unit_id,
        "positive_text": spec["positive_text"],
        "negative_text": spec["negative_text"],
        "selected_feature_id": ranked[0]["feature_id"],
        "score_direction": "higher activation supports the positive text; no sign flip",
        "top_diagnostic": ranked,
    }
    _write_frozen_json(output, result)
    return result


def run_pool(
    *,
    config_path: str | Path,
    index: str | Path,
    checkpoint: str | Path,
    output: str | Path,
    ks: Sequence[int] | None = None,
    threads: int | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> dict[str, Any]:
    """Pool every image's saved hidden states with the frozen SAE over the K grid (default ``pooling.k_grid``).

    Activation paths in the index are relative to the index file's directory.
    """
    from dscope.applications.readout.pooling import pool_saved_activations
    from dscope.sae.checkpoint import load_checkpoint

    config = load_config(config_path)
    images = _index(config, index)
    k_grid = [int(k) for k in (ks or config["pooling"]["k_grid"])]
    bundle = load_checkpoint(checkpoint, map_location="cpu")
    bundle.sae.float().train(False).requires_grad_(False)
    expected_features = int(config["sae"]["n_features"])
    if int(bundle.sae.config.n_features) != expected_features:
        raise ValueError(f"checkpoint has {bundle.sae.config.n_features} features, expected {expected_features}")
    if threads:
        torch.set_num_threads(threads)
    pooled = pool_saved_activations(images, Path(index).parent, bundle, k_grid, progress=progress)
    save_pooled_scores(output, pooled, k_grid, str(config["sae"]["unit_id"]))
    return {"images": len(images), "k": k_grid, "features": int(pooled.shape[-1]), "output": str(output)}


def run_image_baseline(
    *,
    config_path: str | Path,
    index: str | Path,
    output: str | Path,
    device: str = "cpu",
    cache_dir: str | None = None,
    local_files_only: bool = False,
) -> dict[str, Any]:
    """Score every final image by SigLIP cosine to the positive minus the negative text (``image_scores.csv``).

    Image paths in the index are relative to the index file's directory.
    """
    from PIL import Image
    from transformers import AutoModel, AutoProcessor

    config = load_config(config_path)
    images = _index(config, index)
    spec = config["image_baseline"]
    encoder = spec["encoder"]
    kwargs = {"revision": encoder["revision"], "cache_dir": cache_dir, "local_files_only": local_files_only}
    processor = cast(Any, AutoProcessor).from_pretrained(encoder["model"], **kwargs)
    model = AutoModel.from_pretrained(encoder["model"], **kwargs).to(device).train(False)
    root = Path(index).parent
    rows: list[dict[str, Any]] = []
    with torch.inference_mode():
        inputs = processor(
            text=[spec["positive_text"], spec["negative_text"]],
            padding="max_length",
            max_length=int(spec["text_max_length"]),
            truncation=True,
            return_tensors="pt",
        ).to(device)
        text_features = model.get_text_features(**inputs)
        text = getattr(text_features, "pooler_output", text_features).float().cpu().numpy()
        batch_size = int(spec["batch_size"])
        for start in range(0, len(images), batch_size):
            batch = images[start : start + batch_size]
            pixels = []
            for image in batch:
                path = Path(image.image_path)
                with Image.open(path if path.is_absolute() else root / path) as handle:
                    pixels.append(handle.convert("RGB"))
            features = model.get_image_features(**processor(images=pixels, return_tensors="pt").to(device))
            features = getattr(features, "pooler_output", features)
            scores = text_contrast_scores(features.float().cpu().numpy(), text[0], text[1])
            rows.extend(
                {"row_index": image.row_index, "image_id": image.image_id, "siglip_score": float(score)}
                for image, score in zip(batch, scores, strict=True)
            )
            for pixel in pixels:
                pixel.close()
    _write_csv(Path(output), rows)
    return {"images": len(rows), "output": str(output)}


def run_select_discovery(
    *,
    config_path: str | Path,
    index: str | Path,
    labels: str | Path,
    scores: str | Path,
    output: str | Path,
    k: int | None = None,
) -> dict[str, Any]:
    """Freeze the feature with the largest AUROC on the labeled discovery images at one K.

    ``k`` defaults to ``pooling.reporting_k``. Only discovery labels are
    required and read before the selection is written.
    """
    config = load_config(config_path)
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"discovery selection is already frozen: {output}")
    images = _index(config, index)
    discovery_labels = _labels(config, labels, images, discovery_only=True)
    k = int(k or config["pooling"]["reporting_k"])
    _, values = load_pooled_scores(scores, k=k)
    discovery = [image for image in images if image.split == DISCOVERY]
    choice = select_discovery_feature(
        values[[image.row_index for image in discovery], 0, :],
        np.array([discovery_labels[image.image_id] for image in discovery], dtype=np.float64),
    )
    choice.pop("aurocs")
    result = {
        "unit_id": config["sae"]["unit_id"],
        "aggregation_k": k,
        **choice,
        "score_direction": "higher activation supports human y_image=1; no sign flip",
    }
    _write_frozen_json(output, result)
    return result


def _read_image_scores(path: str | Path, images: Sequence[ReadoutImage]) -> NDArray[np.float64]:
    with Path(path).open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if [(int(row["row_index"]), row["image_id"]) for row in rows] != [
        (image.row_index, image.image_id) for image in images
    ]:
        raise ValueError("image-baseline scores must follow the complete image index")
    return np.array([float(row["siglip_score"]) for row in rows], dtype=np.float64)


def _selection(path: str | Path, unit_id: str) -> dict[str, Any]:
    selection = json.loads(Path(path).read_text(encoding="utf-8"))
    if selection["unit_id"] != unit_id:
        raise ValueError(f"{path} belongs to a different SAE unit")
    return cast(dict[str, Any], selection)


def run_evaluate(
    *,
    config_path: str | Path,
    index: str | Path,
    scores: str | Path,
    output: str | Path,
    k: int | None = None,
    labels: str | Path | None = None,
    text_selection: str | Path | None = None,
    discovery_selection: str | Path | None = None,
    image_scores: str | Path | None = None,
) -> dict[str, Any]:
    """Evaluate the frozen readouts on the held-out split and write ``results.json``.

    Methods: ``A_text_selected_feature`` (``text_selection``),
    ``B_discovery_selected_feature`` (``discovery_selection``) and
    ``C_image_siglip`` (``image_scores``); at least one is required. Without
    ``labels`` only the prompt-label population is scored.
    """
    config = load_config(config_path)
    unit_id = str(config["sae"]["unit_id"])
    images = _index(config, index)
    k = int(k or config["pooling"]["reporting_k"])
    _, values = load_pooled_scores(scores, k=k)
    method_scores: dict[str, NDArray[Any]] = {}
    if text_selection:
        text = _selection(text_selection, unit_id)
        method_scores["A_text_selected_feature"] = values[:, 0, int(text["selected_feature_id"])]
    if discovery_selection:
        discovery = _selection(discovery_selection, unit_id)
        method_scores["B_discovery_selected_feature"] = values[:, 0, int(discovery["selected_feature_id"])]
    if image_scores:
        method_scores["C_image_siglip"] = _read_image_scores(image_scores, images)
    if not method_scores:
        raise ValueError("evaluate needs at least one of --text-selection, --discovery-selection, --image-scores")
    image_labels = _labels(config, labels, images) if labels else None
    bootstrap = BootstrapConfig.from_config(config["evaluation"]["bootstrap"])
    result = {"aggregation_k": k, **evaluate_readout(images, image_labels, method_scores, bootstrap)}
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def run_k_sensitivity(
    *,
    config_path: str | Path,
    index: str | Path,
    labels: str | Path,
    scores: str | Path,
    discovery_selection: str | Path,
    output: str | Path,
) -> dict[str, list[dict[str, Any]]]:
    """Write the K-sensitivity tables as ``<output>/<table>.csv`` for the frozen discovery feature.

    Tables: ``discovery_choices``, ``summary``, ``fixed_delta_vs_reference``
    (paired scene bootstrap against ``evaluation.k_sensitivity_reference_k``)
    and ``same_prompt_pairs``.
    """
    config = load_config(config_path)
    unit_id = str(config["sae"]["unit_id"])
    images = _index(config, index)
    image_labels = _labels(config, labels, images)
    ks, values = load_pooled_scores(scores)
    tables = k_sensitivity(
        images,
        image_labels,
        values,
        ks,
        fixed_feature=int(_selection(discovery_selection, unit_id)["selected_feature_id"]),
        reference_k=int(config["evaluation"]["k_sensitivity_reference_k"]),
        token_count=int(config["sae"]["token_count"]),
        bootstrap=BootstrapConfig.from_config(config["evaluation"]["bootstrap"]),
    )
    directory = Path(output)
    for name, rows in tables.items():
        _write_csv(directory / f"{name}.csv", rows)
    return tables
