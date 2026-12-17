from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import torch
from scripts.steering_eval.baselines import FluxSpaceEdit, SegaGuidance, style_terms, substring_spans
from scripts.steering_eval.slider_baseline import positive_phrase, subject_word
from torch import nn


def test_style_terms_and_substring_spans_follow_the_authors_matching() -> None:
    assert style_terms("clean_shaved face") == ["clean", "shaved", "face"]
    assert substring_spans("A Red dress, red car", ["red"]) == [(2, 5), (13, 16)]


def test_subject_fallbacks_and_renamed_phrases() -> None:
    assert subject_word("a smartphone lying face up on a table", "phone") == "smartphone"
    assert subject_word("a white heron standing in a marsh", "bird") == "heron"
    assert positive_phrase("cracked phone screen", "smartphone", "phone") == "cracked smartphone screen"
    assert positive_phrase("bird with spread wings", "heron", "bird") == "heron with spread wings"
    assert positive_phrase("full beard", "man", "face") == "man with full beard"


class FakeTransformer(nn.Module):
    """Output = latents + per-row mean of the text condition (broadcast over channels and positions)."""

    def forward(self, hidden_states: torch.Tensor, **kwargs: Any) -> Any:
        text = kwargs["encoder_hidden_states"].float().mean((1, 2))
        out = hidden_states + text[:, None, None, None] * torch.arange(1, 5).float().view(1, 4, 1, 1)
        return (out,) if not kwargs.get("return_dict", True) else SimpleNamespace(sample=out)


def test_sega_zero_strength_is_exact_and_masks_select_the_edit() -> None:
    transformer = FakeTransformer()
    rows, latents = 2, torch.randn(2, 4, 8, 8)
    text = (torch.zeros(rows, 5, 3), torch.ones(rows, 5, dtype=torch.long))
    edit = (torch.full((rows, 5, 3), 2.0), torch.ones(rows, 5, dtype=torch.long))
    null = (torch.full((rows, 5, 3), 1.0), torch.ones(rows, 5, dtype=torch.long))
    kwargs = {"encoder_hidden_states": text[0], "encoder_attention_mask": text[1], "return_dict": False}
    base = transformer(latents, **kwargs)[0]
    with SegaGuidance(transformer, edit, null, torch.tensor([0.0, 1.0]), None):
        out = transformer(latents, **kwargs)[0]
    assert torch.equal(out[0], base[0])
    kept = (out[1] != base[1]).flatten(1).float().mean(1)  # psi is constant per channel: the quantile keeps all ties
    assert torch.all(kept > 0)
    region = torch.zeros(rows, 1, 8, 8)
    region[:, :, :2] = 1
    with SegaGuidance(transformer, edit, null, torch.tensor([1.0, 1.0]), region):
        out = transformer(latents, **kwargs)[0]
    changed = (out != base).any(1)
    assert changed[:, :2].all() and not changed[:, 2:].any()
    assert transformer.forward.__name__ == "forward"  # restored


class FakeAttention(nn.Module):
    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.to_q, self.to_k, self.to_v = nn.Linear(dim, dim), nn.Linear(dim, dim), nn.Linear(dim, dim)
        self.norm_q = self.norm_k = None

    def forward(self, hidden: torch.Tensor, encoder_hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> Any:
        q, k, v = self.to_q(hidden), self.to_k(encoder_hidden_states), self.to_v(encoder_hidden_states)
        weights = (q @ k.transpose(1, 2) / q.shape[-1] ** 0.5 + attention_mask).softmax(-1)
        return weights @ v


class FakeSana(nn.Module):
    def __init__(self, dim: int = 8, heads: int = 2) -> None:
        super().__init__()
        self.config = SimpleNamespace(num_attention_heads=heads, attention_head_dim=dim // heads)
        self.caption_projection = nn.Linear(dim, dim)
        self.caption_norm = nn.Identity()
        self.transformer_blocks = nn.ModuleList([SimpleBlock(dim, heads)])

    def forward(
        self, hidden: torch.Tensor, encoder_hidden_states: torch.Tensor, encoder_attention_mask: torch.Tensor
    ) -> Any:
        text = self.caption_projection(encoder_hidden_states)
        bias = ((1 - encoder_attention_mask.float()) * -10000.0).unsqueeze(1)
        return [block(hidden, text, bias) for block in self.transformer_blocks][0]


class SimpleBlock(nn.Module):
    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.attn2 = FakeAttention(dim, heads)

    def forward(self, hidden: torch.Tensor, text: torch.Tensor, bias: torch.Tensor) -> Any:
        return self.attn2(hidden, encoder_hidden_states=text, attention_mask=bias)


def test_fluxspace_zero_strength_is_exact_norms_are_kept_and_region_gates_tokens() -> None:
    torch.manual_seed(0)
    model = FakeSana()
    rows, tokens, words = 2, 6, 4
    hidden = torch.randn(rows, tokens, 8)
    base_text, mask = torch.randn(rows, words, 8), torch.ones(rows, words, dtype=torch.long)
    edit, null = (torch.randn(rows, words, 8), mask), (torch.randn(rows, words, 8), mask)
    keyword = torch.zeros(rows, words)
    keyword[:, 1:3] = 1
    base = model(hidden, base_text, mask)
    region = torch.zeros(rows, tokens)
    region[:, :3] = 1
    with FluxSpaceEdit(model, edit, null, keyword, torch.tensor([0.0, 2.0]), region) as fluxspace:
        out = model(hidden, encoder_hidden_states=base_text, encoder_attention_mask=mask)
    assert fluxspace.calls == 1
    assert torch.equal(out[0], base[0])
    assert torch.allclose(out[1].norm(dim=-1), base[1].norm(dim=-1), atol=1e-5)
    assert not torch.allclose(out[1, :3], base[1, :3]) and torch.allclose(out[1, 3:], base[1, 3:])
    with FluxSpaceEdit(model, edit, null, keyword, torch.tensor([1.0, 1.0]), None):
        native = model(hidden, encoder_hidden_states=base_text, encoder_attention_mask=mask)
    assert not torch.allclose(native, base)
