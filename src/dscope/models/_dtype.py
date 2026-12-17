"""Torch dtype helpers for adapters."""

from __future__ import annotations

from typing import Any

import torch


def resolve_torch_dtype(value: Any) -> torch.dtype | None:
    """Resolve config dtype names to torch dtypes."""
    if value is None:
        return None
    if isinstance(value, torch.dtype):
        return value
    normalized = str(value).lower()
    mapping = {
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp16": torch.float16,
        "float16": torch.float16,
        "fp32": torch.float32,
        "float32": torch.float32,
    }
    if normalized not in mapping:
        raise ValueError(f"unsupported torch dtype: {value}")
    return mapping[normalized]
