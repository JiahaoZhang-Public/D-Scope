"""Shared activation cache: one held-out image/activation corpus reused by every feature catalog and index.

``build_activation_cache`` generates ``image_count`` prompts from the evaluation split or a dedicated file
once with a model environment, saving the JPEG images and the hooked layer's
``[batch, tokens, hidden]`` activations (bfloat16 safetensors shards), and
writes a checksummed ``manifest.json`` plus ``COMPLETE.json``. The catalog
(``dscope.evidence.catalog``) and index (``dscope.index.build``) builds read it
back with ``load_cache_manifest`` instead of regenerating images for each SAE.

The ``record_schema`` values are the on-disk format identifiers of existing
caches and are kept unchanged.
"""

from __future__ import annotations

import json
from collections import OrderedDict
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

import torch
from PIL import Image
from safetensors.torch import save_file
from torch import Tensor

from dscope.data import load_laion_coco_prompts, partition_prompts
from dscope.hub.digest import ids_sha256, sha256_file
from dscope.models import get_visual_adapter
from dscope.models.environment import ModelEnvironment, load_yaml_mapping, resolve_environment
from dscope.train.io import write_json

__all__ = ["CACHE_SCHEMA", "ImageCache", "build_activation_cache", "load_cache_manifest"]

CACHE_SCHEMA = "e303-index-activation-cache.v1"


def _model_call_config(environment: ModelEnvironment) -> dict[str, Any]:
    return dict(environment.inference)


def load_cache_manifest(path: str | Path) -> tuple[Path, dict[str, Any]]:
    """Return the resolved manifest path and its content; the cache must be complete."""
    manifest_path = Path(path).expanduser().resolve()
    loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict) or loaded.get("record_schema") != CACHE_SCHEMA:
        raise ValueError("unsupported activation-cache manifest")
    complete = manifest_path.parent / "COMPLETE.json"
    if not complete.is_file():
        raise RuntimeError("activation cache is not complete")
    return manifest_path, loaded


@torch.inference_mode()
def build_activation_cache(
    *,
    protocol_path: str | Path,
    environment_id: str,
    prompt_path: str | Path,
    output_dir: str | Path,
    image_count: int,
    prompt_batch_size: int,
    generation_seed_offset: int,
    device: str,
    cache_dir: str | None,
    local_files_only: bool,
    jpeg_quality: int,
    all_prompts: bool = False,
) -> dict[str, Any]:
    """Generate one shared held-out image/activation corpus for the SAE indexes of one model."""
    if image_count <= 0 or prompt_batch_size <= 0 or image_count % prompt_batch_size:
        raise ValueError("image_count must be positive and divisible by prompt_batch_size")
    output = Path(output_dir).expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"activation-cache output is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    images_dir = output / "images"
    shards_dir = output / "activation_shards"
    images_dir.mkdir()
    shards_dir.mkdir()

    protocol = load_yaml_mapping(protocol_path)
    environment = resolve_environment(
        protocol,
        environment_id,
        device=device,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
    )
    if environment.adapter_name not in {"sana_sprint", "nitro_pixart"}:
        raise ValueError("feature indexes must be grounded in a distilled training-model environment")
    dataset = load_laion_coco_prompts(prompt_path)
    if not all_prompts:
        _, _, dataset = partition_prompts(dataset, validation_fraction=0.025, evaluation_fraction=0.025, seed=0)
    records = list(dataset[:image_count])
    if len(records) != image_count:
        source = "prompt file" if all_prompts else "evaluation split"
        raise ValueError(f"{source} contains only {len(records)} records")

    adapter = get_visual_adapter(environment.adapter_name)
    model_config = dict(environment.model_config)
    model_config.update({"load_vae": True, "progress_bar": False})
    adapter.load(model_config)
    experiment = cast(Mapping[str, Any], protocol["experiment"])
    hook_spec = adapter.resolve_visual_hook(int(experiment["layer"]), str(experiment["hook_mode"]))
    inference = _model_call_config(environment)
    image_rows: list[dict[str, Any]] = []
    shard_rows: list[dict[str, Any]] = []
    expected_shape: tuple[int, int] | None = None
    for start in range(0, image_count, prompt_batch_size):
        batch_records = records[start : start + prompt_batch_size]
        seed = generation_seed_offset + start // prompt_batch_size
        generator = torch.Generator(device=adapter.device.type).manual_seed(seed)
        result = adapter.generate_images_and_capture_visual_activations(
            [record.prompt for record in batch_records],
            [hook_spec],
            inference,
            generator=generator,
            output_type="pil",
        )
        value = result.value
        if not isinstance(value, dict):
            raise TypeError("activation-cache generation must return a mapping")
        images = value.get("images")
        activations = value.get("activations")
        if not isinstance(images, list) or not isinstance(activations, dict):
            raise TypeError("activation-cache result is missing images or activations")
        tensor = activations.get(hook_spec.name)
        if not isinstance(tensor, Tensor) or tensor.ndim != 3:
            raise TypeError("activation-cache hook must return [batch, tokens, hidden]")
        if tensor.shape[0] != len(batch_records):
            raise ValueError("distilled activation batch does not match prompt batch")
        shape = (int(tensor.shape[1]), int(tensor.shape[2]))
        if expected_shape is None:
            expected_shape = shape
        elif shape != expected_shape:
            raise ValueError("activation shape changed within one cache")

        image_paths: list[str] = []
        for offset, (record, image) in enumerate(zip(batch_records, images, strict=True)):
            if not isinstance(image, Image.Image):
                raise TypeError("activation-cache generator must return PIL images")
            sample_index = start + offset
            relative = Path("images") / f"{sample_index:06d}.jpg"
            image.convert("RGB").save(output / relative, format="JPEG", quality=jpeg_quality)
            image_paths.append(relative.as_posix())
            image_rows.append(
                {
                    "sample_index": sample_index,
                    "prompt_id": record.id,
                    "prompt": record.prompt,
                    "generation_seed": seed,
                    "image_path": relative.as_posix(),
                }
            )
            image.close()

        shard_relative = Path("activation_shards") / f"{start:06d}.safetensors"
        save_file(
            {"activations": tensor.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()},
            str(output / shard_relative),
        )
        shard_rows.append(
            {
                "start": start,
                "count": len(batch_records),
                "path": shard_relative.as_posix(),
                "sha256": sha256_file(output / shard_relative),
                "image_paths": image_paths,
            }
        )
        del result, value, images, activations, tensor

    assert expected_shape is not None
    prompt_sha256 = sha256_file(prompt_path)
    manifest = {
        "record_schema": CACHE_SCHEMA,
        "environment_id": environment.environment_id,
        "family": environment.family,
        "adapter": environment.adapter_name,
        "model": environment.model_config["checkpoint"],
        "model_revision": environment.model_config["revision"],
        "inference": inference,
        "layer": int(experiment["layer"]),
        "hook_mode": str(experiment["hook_mode"]),
        "hook_name": hook_spec.name,
        "image_count": image_count,
        "prompt_batch_size": prompt_batch_size,
        "generation_seed_offset": generation_seed_offset,
        "prompt_path_sha256": prompt_sha256,
        "prompt_ids_sha256": ids_sha256([record.id for record in records]),
        "activation_dtype": "bfloat16",
        "activation_shape_per_image": [expected_shape[0], expected_shape[1]],
        "token_grid": list(environment.token_grid),
        "images": image_rows,
        "shards": shard_rows,
    }
    write_json(output / "manifest.json", manifest)
    write_json(
        output / "COMPLETE.json",
        {
            "record_schema": "e303-index-activation-cache-complete.v1",
            "manifest_sha256": sha256_file(output / "manifest.json"),
            "image_count": image_count,
            "shard_count": len(shard_rows),
        },
    )
    return manifest


class ImageCache:
    """Small LRU cache of RGB cache images keyed by sample index."""

    def __init__(self, root: Path, max_items: int = 128) -> None:
        self.root = root
        self.max_items = max_items
        self.items: OrderedDict[int, Image.Image] = OrderedDict()

    def get(self, index: int, relative_path: str) -> Image.Image:
        """Return image ``index`` (loaded from ``root / relative_path`` on a miss)."""
        image = self.items.get(index)
        if image is not None:
            self.items.move_to_end(index)
            return image
        image = Image.open(self.root / relative_path).convert("RGB")
        self.items[index] = image
        if len(self.items) > self.max_items:
            _, evicted = self.items.popitem(last=False)
            evicted.close()
        return image

    def close(self) -> None:
        """Close every cached image."""
        while self.items:
            _, image = self.items.popitem(last=False)
            image.close()
