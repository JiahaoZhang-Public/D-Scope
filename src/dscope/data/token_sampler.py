"""Prompt batch sampling."""

from __future__ import annotations

import random
from collections.abc import Iterator, Sequence

from dscope.data.prompts import PromptRecord


class PromptBatchSampler:
    """Deterministic prompt mini-batch sampler."""

    def __init__(
        self,
        records: Sequence[PromptRecord],
        *,
        batch_size: int,
        seed: int = 0,
        shuffle: bool = True,
        drop_last: bool = False,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if not records:
            raise ValueError("records cannot be empty")
        self.records = list(records)
        self.batch_size = batch_size
        self.seed = seed
        self.shuffle = shuffle
        self.drop_last = drop_last

    def __iter__(self) -> Iterator[list[PromptRecord]]:
        records = list(self.records)
        if self.shuffle:
            random.Random(self.seed).shuffle(records)
        for start in range(0, len(records), self.batch_size):
            batch = records[start : start + self.batch_size]
            if len(batch) < self.batch_size and self.drop_last:
                continue
            yield batch
