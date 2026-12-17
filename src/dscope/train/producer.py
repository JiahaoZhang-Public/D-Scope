"""Prompt-to-activation production for single- and multi-SAE training."""

from __future__ import annotations

import random
import time
from typing import Any, Literal

import torch

from dscope.data import (
    PromptBatchSampler,
    PromptDataset,
    load_laion_coco_prompts,
    partition_prompts,
    split_prompts,
)
from dscope.hooks import HookSpec, load_hook_specs
from dscope.models import get_adapter
from dscope.models.base import ModelAdapter, VisualModelAdapter
from dscope.train.streams import MultiLayerProducerBatch


class PromptActivationProducer:
    """Produce activation chunks from prompt batches through a model adapter."""

    def __init__(
        self,
        config: dict[str, Any],
        *,
        seed_offset: int = 0,
        split: Literal["train", "validation", "evaluation"] = "train",
        max_records: int | None = None,
        shuffle: bool = True,
        prompt_batch_size: int | None = None,
        adapter: ModelAdapter | None = None,
    ) -> None:
        data_config = config.get("data", {})
        runtime_config = config.get("runtime", {})
        activation_config = config.get("activation", {})
        self.inference_config = config.get("inference", {})
        self.adapter = adapter or load_configured_adapter(config)
        layer = activation_config.get("layer")
        self.hook_specs = load_hook_specs(
            activation_config["hooks"],
            layer=None if layer is None else int(layer),
        )
        if layer is not None and len(self.hook_specs) == 1:
            self.hook_name = self.hook_specs[0].name
        else:
            self.hook_name = activation_config.get("hook_name") or self.hook_specs[0].name
        dataset = load_laion_coco_prompts(data_config["prompt_path"])
        evaluation_fraction = data_config.get("evaluation_fraction")
        if evaluation_fraction is None:
            train, validation = split_prompts(
                dataset,
                validation_fraction=float(data_config.get("validation_fraction", 0.05)),
                seed=int(data_config.get("seed", 0)),
            )
            evaluation = PromptDataset([])
        else:
            train, validation, evaluation = partition_prompts(
                dataset,
                validation_fraction=float(data_config.get("validation_fraction", 0.025)),
                evaluation_fraction=float(evaluation_fraction),
                seed=int(data_config.get("seed", 0)),
            )
        records = {"train": train, "validation": validation, "evaluation": evaluation}[split]
        records_list = list(records)
        self.seed = int(data_config.get("seed", 0)) + seed_offset
        if max_records is not None and max_records <= 0:
            raise ValueError("max_records must be positive")
        self.batch_size = int(prompt_batch_size or runtime_config.get("prompt_batch_size", 1))
        self.records = records_list
        self.max_records = max_records
        self.split = split
        self.shuffle = shuffle
        self.epoch = 0
        self._iterator = iter(self._sampler())
        self._pending_records: list[Any] = []

    def __call__(self) -> dict[str, Any]:
        """Return one activation chunk."""
        batch = self._next_prompt_batch()
        prompts = [record.prompt for record in batch]
        producer_start = time.perf_counter()
        if not hasattr(self.adapter, "capture_visual_activations"):
            raise TypeError(f"adapter {self.adapter.name!r} does not capture visual activations")
        result = self.adapter.capture_visual_activations(
            prompts,
            self.hook_specs,
            self.inference_config,
        )
        activations = result.value
        if not isinstance(activations, dict):
            raise TypeError("adapter activation result must be a hook-name tensor mapping")
        if self.hook_name not in activations:
            available = ", ".join(sorted(activations))
            raise KeyError(f"hook {self.hook_name!r} not captured; available: {available}")
        selected = activations[self.hook_name]
        if not isinstance(selected, torch.Tensor):
            raise TypeError("captured activation must be a torch.Tensor")
        producer_seconds = time.perf_counter() - producer_start
        activation_tokens = int(selected.numel() // selected.shape[-1])
        return {
            "x": selected,
            "metadata": {
                **result.metadata,
                "prompt_ids": [record.id for record in batch],
                "hook_name": self.hook_name,
                "epoch": self.epoch,
                "split": self.split,
                "prompt_count": len(batch),
                "producer_seconds": producer_seconds,
                "activation_tokens_generated": activation_tokens,
                "images_generated": len(batch),
            },
        }

    def _next_prompt_batch(self) -> list[Any]:
        """Return a full prompt batch, carrying an epoch tail into the next epoch."""
        batch: list[Any] = []
        while len(batch) < self.batch_size:
            if not self._pending_records:
                try:
                    self._pending_records = list(next(self._iterator))
                except StopIteration:
                    self.epoch += 1
                    self._iterator = iter(self._sampler())
                    self._pending_records = list(next(self._iterator))
            take = min(self.batch_size - len(batch), len(self._pending_records))
            batch.extend(self._pending_records[:take])
            del self._pending_records[:take]
        return batch

    def _sampler(self) -> PromptBatchSampler:
        records = self._epoch_records()
        return PromptBatchSampler(
            records,
            batch_size=self.batch_size,
            seed=self.seed + self.epoch,
            shuffle=self.shuffle,
        )

    def _epoch_records(self) -> list[Any]:
        if self.max_records is None or self.max_records >= len(self.records):
            return list(self.records)
        return random.Random(self.seed + self.epoch).sample(
            self.records,
            self.max_records,
        )


class MultiPromptActivationProducer:
    """Run one visual-model forward and return every requested hook tensor."""

    def __init__(
        self,
        config: dict[str, Any],
        *,
        adapter: VisualModelAdapter,
        hook_specs: list[HookSpec],
        prompt_batch_size: int,
        split: Literal["train", "validation", "evaluation"] = "train",
        seed_offset: int = 0,
        shuffle: bool = True,
    ) -> None:
        if not hook_specs:
            raise ValueError("multi-hook producer requires at least one hook")
        if prompt_batch_size <= 0:
            raise ValueError("prompt_batch_size must be positive")
        data_config = config.get("data", {})
        dataset = load_laion_coco_prompts(data_config["prompt_path"])
        evaluation_fraction = data_config.get("evaluation_fraction")
        if evaluation_fraction is None:
            train, validation = split_prompts(
                dataset,
                validation_fraction=float(data_config.get("validation_fraction", 0.05)),
                seed=int(data_config.get("seed", 0)),
            )
            evaluation = PromptDataset([])
        else:
            train, validation, evaluation = partition_prompts(
                dataset,
                validation_fraction=float(data_config.get("validation_fraction", 0.025)),
                evaluation_fraction=float(evaluation_fraction),
                seed=int(data_config.get("seed", 0)),
            )
        partitions = {"train": train, "validation": validation, "evaluation": evaluation}
        self.records = list(partitions[split])
        if not self.records:
            raise ValueError(f"prompt split is empty: {split}")
        self.adapter = adapter
        self.hook_specs = hook_specs
        self.prompt_batch_size = prompt_batch_size
        self.inference_config = dict(config.get("inference", {}))
        self.seed = int(data_config.get("seed", 0)) + seed_offset
        self.split = split
        self.shuffle = shuffle
        self.epoch = 0
        self.calls = 0
        self._iterator = iter(self._sampler())
        self._pending_records: list[Any] = []

    def __call__(self) -> MultiLayerProducerBatch:
        batch = self._next_prompt_batch()
        prompts = [record.prompt for record in batch]
        generator = torch.Generator(device=self.adapter.device)
        generator.manual_seed(self.seed + self.calls)
        self._synchronize()
        started = time.perf_counter()
        result = self.adapter.capture_visual_activations(
            prompts,
            self.hook_specs,
            self.inference_config,
            generator=generator,
        )
        self._synchronize()
        producer_seconds = time.perf_counter() - started
        activations = result.value
        if not isinstance(activations, dict):
            raise TypeError("adapter activation result must be a hook-name tensor mapping")
        expected = {spec.name for spec in self.hook_specs}
        if set(activations) != expected:
            raise RuntimeError(f"captured hooks mismatch: {sorted(activations)} != {sorted(expected)}")
        first = activations[self.hook_specs[0].name]
        if not isinstance(first, torch.Tensor):
            raise TypeError("captured activation must be a tensor")
        token_count = int(first.numel() // first.shape[-1])
        self.calls += 1
        return MultiLayerProducerBatch(
            x=activations,
            metadata={
                **result.metadata,
                "prompt_ids": [record.id for record in batch],
                "prompt_count": len(batch),
                "activation_tokens_generated": token_count,
                "images_generated": len(batch),
                "producer_seconds": producer_seconds,
                "epoch": self.epoch,
                "split": self.split,
                "hook_names": [spec.name for spec in self.hook_specs],
            },
        )

    def _next_prompt_batch(self) -> list[Any]:
        batch: list[Any] = []
        while len(batch) < self.prompt_batch_size:
            if not self._pending_records:
                try:
                    self._pending_records = list(next(self._iterator))
                except StopIteration:
                    self.epoch += 1
                    self._iterator = iter(self._sampler())
                    self._pending_records = list(next(self._iterator))
            take = min(self.prompt_batch_size - len(batch), len(self._pending_records))
            batch.extend(self._pending_records[:take])
            del self._pending_records[:take]
        return batch

    def _sampler(self) -> PromptBatchSampler:
        records = list(self.records)
        if self.shuffle:
            random.Random(self.seed + self.epoch).shuffle(records)
        return PromptBatchSampler(
            records,
            batch_size=self.prompt_batch_size,
            seed=self.seed + self.epoch,
            shuffle=False,
        )

    def _synchronize(self) -> None:
        if self.adapter.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(self.adapter.device)


def load_configured_adapter(config: dict[str, Any]) -> ModelAdapter:
    """Load the model adapter selected by config for reuse across activation streams."""
    model_config = dict(config.get("model", {}))
    if "type" not in model_config:
        raise ValueError("model.type is required for a real activation stream")
    model_config.setdefault("device", config.get("runtime", {}).get("device", "cuda"))
    adapter = get_adapter(str(model_config["type"]))
    adapter.load(model_config)
    return adapter
