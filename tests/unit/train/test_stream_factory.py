from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

import torch

from dscope.data.prompts import load_prompt_jsonl, split_prompts
from dscope.hooks import HookSpec
from dscope.models import register_adapter
from dscope.models.base import AdapterBatch
from dscope.train.producer import load_configured_adapter
from dscope.train.streams.factory import build_stream_factory


class FakePromptAdapter:
    name = "fake_prompt"

    def load(self, config: Mapping[str, Any]) -> None:
        self.config = dict(config)
        self.load_count = getattr(self, "load_count", 0) + 1

    def encode_prompts(self, prompts: Sequence[str]) -> AdapterBatch:
        return AdapterBatch(value=list(prompts))

    def sample_latents(self, batch_size: int, seed: int | None = None) -> AdapterBatch:
        return AdapterBatch(value=None)

    def get_timesteps(self, num_inference_steps: int) -> AdapterBatch:
        return AdapterBatch(value=torch.tensor([1.0]))

    def forward_visual(
        self,
        latents: Any,
        timestep: Any,
        text_condition: Any,
        hooks: Any | None = None,
    ) -> AdapterBatch:
        return AdapterBatch(value={})

    def forward_text(self, prompts: Sequence[str], hooks: Any | None = None) -> AdapterBatch:
        return AdapterBatch(value={})

    def decode_latents(self, latents: Any) -> AdapterBatch:
        return AdapterBatch(value=latents)

    def capture_visual_activations(
        self,
        prompts: Sequence[str],
        hook_specs: Sequence[HookSpec],
        inference: Mapping[str, Any],
    ) -> AdapterBatch:
        _ = inference
        x = torch.ones(len(prompts), 3, 4)
        return AdapterBatch(value={hook_specs[0].name: x}, metadata={"model": self.name})


def test_real_stream_factory_uses_prompt_adapter(tmp_path) -> None:
    register_adapter("fake_prompt", FakePromptAdapter, overwrite=True)
    prompt_path = tmp_path / "prompts.jsonl"
    prompt_path.write_text(
        "\n".join(json.dumps({"id": str(index), "prompt": f"prompt {index}"}) for index in range(4)),
        encoding="utf-8",
    )
    hooks_path = tmp_path / "hooks.yaml"
    hooks_path.write_text(
        """
hook_template:
  name: block_{layer:02d}_resid_post
  module_path: transformer_blocks.{layer}
  activation_type: visual_resid_post
  io: output
hooks:
  - name: fake_hook
    module_path: fake
    activation_type: visual_resid_post
    io: output
""",
        encoding="utf-8",
    )
    config = {
        "data": {
            "prompt_path": str(prompt_path),
            "validation_fraction": 0.25,
            "seed": 0,
        },
        "model": {"type": "fake_prompt"},
        "inference": {"num_inference_steps": 1},
        "activation": {
            "hooks": str(hooks_path),
            "hook_name": "fake_hook",
            "layer": 12,
        },
        "stream": {"buffer_tokens": 6, "shuffle": False, "seed": 0},
        "runtime": {"device": "cpu", "prompt_batch_size": 1},
    }

    stream = build_stream_factory(config)(0)
    batch = stream.next_batch(5)

    assert batch["x"].shape == (5, 4)
    assert batch["metadata"]["chunk_metadata"][0]["hook_name"] == ("block_12_resid_post")


def test_stream_factories_can_share_one_loaded_adapter(tmp_path) -> None:
    register_adapter("fake_prompt", FakePromptAdapter, overwrite=True)
    prompt_path = tmp_path / "prompts.jsonl"
    prompt_path.write_text(
        "\n".join(json.dumps({"id": str(index), "prompt": f"prompt {index}"}) for index in range(8)),
        encoding="utf-8",
    )
    hooks_path = tmp_path / "hooks.yaml"
    hooks_path.write_text(
        """
hooks:
  - name: fake_hook
    module_path: fake
    activation_type: visual_resid_post
    io: output
""",
        encoding="utf-8",
    )
    config = {
        "data": {"prompt_path": str(prompt_path), "validation_fraction": 0.25, "seed": 0},
        "model": {"type": "fake_prompt"},
        "inference": {"num_inference_steps": 1},
        "activation": {"hooks": str(hooks_path), "hook_name": "fake_hook"},
        "stream": {"buffer_tokens": 3, "shuffle": False, "seed": 0},
        "runtime": {"device": "cpu", "prompt_batch_size": 1},
    }

    adapter = load_configured_adapter(config)
    train_stream = build_stream_factory(config, adapter=adapter)(0)
    validation_stream = build_stream_factory(
        config,
        split="validation",
        shuffle=False,
        buffer_tokens=3,
        adapter=adapter,
    )(1)

    assert train_stream.next_batch(3)["x"].shape == (3, 4)
    assert validation_stream.next_batch(3)["x"].shape == (3, 4)
    assert isinstance(adapter, FakePromptAdapter)
    assert adapter.load_count == 1


def test_prompt_producer_fills_batch_across_epoch_boundary(tmp_path) -> None:
    register_adapter("fake_prompt", FakePromptAdapter, overwrite=True)
    prompt_path = tmp_path / "prompts.jsonl"
    prompt_path.write_text(
        "\n".join(json.dumps({"id": str(index), "prompt": f"prompt {index}"}) for index in range(8)),
        encoding="utf-8",
    )
    hooks_path = tmp_path / "hooks.yaml"
    hooks_path.write_text(
        """
hooks:
  - name: fake_hook
    module_path: fake
    activation_type: visual_resid_post
    io: output
""",
        encoding="utf-8",
    )
    config = {
        "data": {"prompt_path": str(prompt_path), "validation_fraction": 0.25, "seed": 0},
        "model": {"type": "fake_prompt"},
        "inference": {"num_inference_steps": 1},
        "activation": {"hooks": str(hooks_path), "hook_name": "fake_hook"},
        "stream": {"buffer_tokens": 24, "shuffle": False, "seed": 0},
        "runtime": {"device": "cpu", "prompt_batch_size": 4},
    }

    batch = build_stream_factory(config)(0).next_batch(24)
    chunk_metadata = batch["metadata"]["refill_chunk_metadata"]

    assert [chunk["prompt_count"] for chunk in chunk_metadata] == [4, 4]
    assert [len(chunk["prompt_ids"]) for chunk in chunk_metadata] == [4, 4]


def test_validation_stream_samples_from_validation_split(tmp_path) -> None:
    register_adapter("fake_prompt", FakePromptAdapter, overwrite=True)
    prompt_path = tmp_path / "prompts.jsonl"
    prompt_path.write_text(
        "\n".join(json.dumps({"id": str(index), "prompt": f"prompt {index}"}) for index in range(20)),
        encoding="utf-8",
    )
    hooks_path = tmp_path / "hooks.yaml"
    hooks_path.write_text(
        """
activation_source: visual
activation_type: visual_resid_post
hooks:
  - name: fake_hook
    module_path: fake
    activation_type: visual_resid_post
    io: output
""",
        encoding="utf-8",
    )
    config = {
        "data": {
            "prompt_path": str(prompt_path),
            "validation_fraction": 0.5,
            "seed": 7,
        },
        "model": {"type": "fake_prompt"},
        "inference": {"num_inference_steps": 1},
        "activation": {
            "hooks": str(hooks_path),
            "hook_name": "fake_hook",
        },
        "stream": {"buffer_tokens": 3, "shuffle": False, "seed": 0},
        "runtime": {"device": "cpu", "prompt_batch_size": 1},
    }
    _train, validation = split_prompts(
        load_prompt_jsonl(prompt_path),
        validation_fraction=0.5,
        seed=7,
    )
    validation_ids = {record.id for record in validation}

    stream = build_stream_factory(
        config,
        split="validation",
        max_records=3,
        shuffle=False,
        buffer_tokens=3,
    )(0)
    batch = stream.next_batch(3)
    sampled_id = batch["metadata"]["chunk_metadata"][0]["prompt_ids"][0]

    assert sampled_id in validation_ids
    assert batch["metadata"]["chunk_metadata"][0]["split"] == "validation"


def test_validation_stream_resamples_each_epoch_from_validation_split(tmp_path) -> None:
    register_adapter("fake_prompt", FakePromptAdapter, overwrite=True)
    prompt_path = tmp_path / "prompts.jsonl"
    prompt_path.write_text(
        "\n".join(json.dumps({"id": str(index), "prompt": f"prompt {index}"}) for index in range(40)),
        encoding="utf-8",
    )
    hooks_path = tmp_path / "hooks.yaml"
    hooks_path.write_text(
        """
activation_source: visual
activation_type: visual_resid_post
hooks:
  - name: fake_hook
    module_path: fake
    activation_type: visual_resid_post
    io: output
""",
        encoding="utf-8",
    )
    config = {
        "data": {
            "prompt_path": str(prompt_path),
            "validation_fraction": 0.5,
            "seed": 11,
        },
        "model": {"type": "fake_prompt"},
        "inference": {"num_inference_steps": 1},
        "activation": {
            "hooks": str(hooks_path),
            "hook_name": "fake_hook",
        },
        "stream": {"buffer_tokens": 3, "shuffle": False, "seed": 0},
        "runtime": {"device": "cpu", "prompt_batch_size": 1},
    }
    _train, validation = split_prompts(
        load_prompt_jsonl(prompt_path),
        validation_fraction=0.5,
        seed=11,
    )
    validation_ids = {record.id for record in validation}

    stream = build_stream_factory(
        config,
        split="validation",
        max_records=3,
        shuffle=False,
        buffer_tokens=3,
    )(0)
    first_epoch = stream.next_batch(3)["metadata"]["chunk_metadata"]
    second_epoch = stream.next_batch(3)["metadata"]["chunk_metadata"]
    first_ids = {chunk["prompt_ids"][0] for chunk in first_epoch}
    second_ids = {chunk["prompt_ids"][0] for chunk in second_epoch}

    assert first_ids <= validation_ids
    assert second_ids <= validation_ids
    assert first_ids != second_ids
