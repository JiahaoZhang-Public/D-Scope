"""Shared activation cache (``dscope.evidence.cache``)."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml
from PIL import Image
from safetensors.torch import load_file

from dscope.evidence import cache
from dscope.hooks import HookSpec
from dscope.hub.digest import sha256_file
from dscope.models.base import AdapterBatch


class _FakeAdapter:
    name = "sana_sprint"
    device = torch.device("cpu")

    def __init__(self) -> None:
        self.seeds: list[int] = []

    def load(self, config: Mapping[str, Any]) -> None:
        self.config = dict(config)

    def resolve_visual_hook(self, layer: int, hook_mode: str) -> HookSpec:
        name = f"layer_{layer}_{hook_mode}"
        return HookSpec(name=name, module_path=f"blocks.{layer}", activation_type="t", io="output")

    def generate_images_and_capture_visual_activations(
        self, prompts: Sequence[str], hook_specs: Sequence[HookSpec], inference: Any, **kwargs: Any
    ) -> AdapterBatch:
        self.seeds.append(kwargs["generator"].initial_seed())
        images = [Image.new("RGB", (8, 8), color=(index * 30, 0, 0)) for index, _ in enumerate(prompts)]
        activations = {spec.name: torch.full((len(prompts), 4, 3), float(len(self.seeds))) for spec in hook_specs}
        return AdapterBatch(value={"images": images, "activations": activations})


def _protocol(tmp_path: Path) -> Path:
    protocol = {
        "experiment": {"layer": 14, "hook_mode": "block_output"},
        "model_environments": [
            {
                "id": "toy",
                "family": "sana",
                "adapter": "sana_sprint",
                "checkpoint": "example/model",
                "revision": "a" * 40,
                "inference_steps": 1,
                "guidance_scale": 0.0,
                "fixed_batch_size": 2,
                "token_grid": [2, 2],
            }
        ],
    }
    path = tmp_path / "protocol.yaml"
    path.write_text(yaml.safe_dump(protocol), encoding="utf-8")
    return path


def test_build_activation_cache_writes_checksummed_shards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    prompts = tmp_path / "prompts.jsonl"
    prompts.write_text(
        "".join(json.dumps({"id": str(index), "prompt": f"prompt {index}"}) + "\n" for index in range(200)),
        encoding="utf-8",
    )
    adapter = _FakeAdapter()
    monkeypatch.setattr(cache, "get_visual_adapter", lambda _name: adapter)

    manifest = cache.build_activation_cache(
        protocol_path=_protocol(tmp_path),
        environment_id="toy",
        prompt_path=prompts,
        output_dir=tmp_path / "cache",
        image_count=4,
        prompt_batch_size=2,
        generation_seed_offset=20000,
        device="cpu",
        cache_dir=None,
        local_files_only=True,
        jpeg_quality=90,
    )

    root = tmp_path / "cache"
    assert manifest["record_schema"] == "e303-index-activation-cache.v1"
    assert manifest["activation_shape_per_image"] == [4, 3]
    assert manifest["hook_name"] == "layer_14_block_output"
    assert manifest["token_grid"] == [2, 2]
    assert adapter.seeds == [20000, 20001]
    assert adapter.config["load_vae"] is True
    assert [row["generation_seed"] for row in manifest["images"]] == [20000, 20000, 20001, 20001]
    for shard in manifest["shards"]:
        assert sha256_file(root / shard["path"]) == shard["sha256"]
        assert load_file(str(root / shard["path"]))["activations"].dtype == torch.bfloat16
    complete = json.loads((root / "COMPLETE.json").read_text())
    assert complete["manifest_sha256"] == sha256_file(root / "manifest.json")
    path, loaded = cache.load_cache_manifest(root / "manifest.json")
    assert path == (root / "manifest.json").resolve()
    assert loaded == json.loads((root / "manifest.json").read_text())


def test_build_activation_cache_rejects_non_empty_output(tmp_path: Path) -> None:
    (tmp_path / "cache").mkdir()
    (tmp_path / "cache" / "stale").write_text("x")
    with pytest.raises(FileExistsError, match="not empty"):
        cache.build_activation_cache(
            protocol_path=tmp_path / "missing.yaml",
            environment_id="toy",
            prompt_path=tmp_path / "missing.jsonl",
            output_dir=tmp_path / "cache",
            image_count=2,
            prompt_batch_size=2,
            generation_seed_offset=0,
            device="cpu",
            cache_dir=None,
            local_files_only=True,
            jpeg_quality=90,
        )


def test_load_cache_manifest_requires_schema_and_completion(tmp_path: Path, activation_cache: Path) -> None:
    (activation_cache.parent / "COMPLETE.json").unlink()
    with pytest.raises(RuntimeError, match="not complete"):
        cache.load_cache_manifest(activation_cache)
    other = tmp_path / "other.json"
    other.write_text(json.dumps({"record_schema": "other"}))
    with pytest.raises(ValueError, match="unsupported"):
        cache.load_cache_manifest(other)


def test_dedicated_prompt_file_uses_input_order_without_resplitting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prompts = tmp_path / "evidence.jsonl"
    prompts.write_text('{"prompt":"a red door"}\n{"prompt":"a tree"}\n')
    monkeypatch.setattr(cache, "get_visual_adapter", lambda _: _FakeAdapter())
    manifest = cache.build_activation_cache(
        protocol_path=_protocol(tmp_path),
        environment_id="toy",
        prompt_path=prompts,
        all_prompts=True,
        output_dir=tmp_path / "evidence",
        image_count=2,
        prompt_batch_size=2,
        generation_seed_offset=20000,
        device="cpu",
        cache_dir=None,
        local_files_only=True,
        jpeg_quality=90,
    )
    assert [row["prompt"] for row in manifest["images"]] == ["a red door", "a tree"]
