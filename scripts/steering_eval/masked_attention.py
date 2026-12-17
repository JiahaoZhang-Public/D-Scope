"""Region-masked SANA linear self-attention for the outside-change analysis.

``MaskedSanaLinearAttnProcessor`` is ``diffusers.models.attention_processor.
SanaLinearAttnProcessor2_0`` with one addition: a per-batch-element token
region mask ``region`` ([batch, tokens], True = region token). Query tokens
outside the region attend only to keys/values of outside tokens (ReLU(K) of the
region tokens is zeroed, which removes both their value and their normaliser
contribution from a second summary); region queries keep the full summary. With
``region`` None, or all False, the output equals the stock processor bit for
bit.

``AttentionMaskController`` installs one processor per transformer block on
``attn1`` and, through a forward pre-hook on the transformer that counts the
sampler calls, enables the region mask on blocks after the steered block in
the first call and on every block in later calls (their input already carries
the edit).
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F  # noqa: N812 - the diffusers spelling
from torch import Tensor, nn


class MaskedSanaLinearAttnProcessor:
    """SANA ReLU linear attention whose outside queries see only outside keys/values."""

    def __init__(self) -> None:
        self.region: Tensor | None = None

    def __call__(
        self,
        attn: Any,
        hidden_states: Tensor,
        encoder_hidden_states: Tensor | None = None,
        attention_mask: Tensor | None = None,
    ) -> Tensor:
        original_dtype = hidden_states.dtype

        if encoder_hidden_states is None:
            encoder_hidden_states = hidden_states

        query = attn.to_q(hidden_states)
        key = attn.to_k(encoder_hidden_states)
        value = attn.to_v(encoder_hidden_states)

        if attn.norm_q is not None:
            query = attn.norm_q(query)
        if attn.norm_k is not None:
            key = attn.norm_k(key)

        query = query.transpose(1, 2).unflatten(1, (attn.heads, -1))
        key = key.transpose(1, 2).unflatten(1, (attn.heads, -1)).transpose(2, 3)
        value = value.transpose(1, 2).unflatten(1, (attn.heads, -1))

        query = F.relu(query)
        key = F.relu(key)

        query, key, value = query.float(), key.float(), value.float()

        value = F.pad(value, (0, 0, 0, 1), mode="constant", value=1.0)
        scores = torch.matmul(value, key)
        hidden_states = torch.matmul(scores, query)

        region = self.region
        if region is not None:
            # key: [B, H, N, d]; hidden_states: [B, H, d + 1, N].
            if region.shape != (key.shape[0], key.shape[2]):
                raise ValueError(f"region mask must be {(key.shape[0], key.shape[2])}, got {tuple(region.shape)}")
            region = region.to(device=key.device, dtype=torch.bool)
            outside_scores = torch.matmul(value, key.masked_fill(region[:, None, :, None], 0.0))
            outside_hidden = torch.matmul(outside_scores, query)
            hidden_states = torch.where(region[:, None, None, :], hidden_states, outside_hidden)

        hidden_states = hidden_states[:, :, :-1] / (hidden_states[:, :, -1:] + 1e-15)
        hidden_states = hidden_states.flatten(1, 2).transpose(1, 2)
        hidden_states = hidden_states.to(original_dtype)

        hidden_states = attn.to_out[0](hidden_states)
        hidden_states = attn.to_out[1](hidden_states)

        if original_dtype == torch.float16:
            hidden_states = hidden_states.clip(-65504, 65504)

        return hidden_states


def block_is_masked(call: int, block: int, steered_block: int) -> bool:
    """First sampler call: only blocks after the steered block; later calls: every block."""
    return block > steered_block if call == 0 else True


class AttentionMaskController:
    """Install masked processors on every ``attn1`` and switch them per sampler call."""

    def __init__(self, transformer: nn.Module, *, steered_block: int = 14) -> None:
        from diffusers.models.attention_processor import SanaLinearAttnProcessor2_0

        blocks = transformer.transformer_blocks  # type: ignore[union-attr]
        self.steered_block = steered_block
        self.processors: list[MaskedSanaLinearAttnProcessor] = []
        for index, block in enumerate(blocks):
            if not isinstance(block.attn1.processor, SanaLinearAttnProcessor2_0):
                raise TypeError(f"block {index} attn1 uses {type(block.attn1.processor).__name__}")
            processor = MaskedSanaLinearAttnProcessor()
            block.attn1.set_processor(processor)
            self.processors.append(processor)
        self.region: Tensor | None = None
        self.calls = 0
        self.handle = transformer.register_forward_pre_hook(self._pre_hook)

    def set_region(self, region: Tensor | None) -> None:
        """Set the [batch, tokens] region for the next generation (None or all False = stock attention)."""
        self.region = region if region is not None and bool(region.any()) else None
        self.calls = 0
        for processor in self.processors:
            processor.region = None

    def _pre_hook(self, _module: nn.Module, _args: tuple[Any, ...]) -> None:
        call = self.calls
        self.calls += 1
        for index, processor in enumerate(self.processors):
            masked = self.region is not None and block_is_masked(call, index, self.steered_block)
            processor.region = self.region if masked else None

    def finish(self, expected_calls: int) -> None:
        """Check the sampler call count and clear the region."""
        calls = self.calls
        self.set_region(None)
        if calls != expected_calls:
            raise RuntimeError(f"transformer ran {calls} times, expected {expected_calls}")
