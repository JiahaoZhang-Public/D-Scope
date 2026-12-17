"""SigLIP text encoding (``dscope.retrieval.text``)."""

from __future__ import annotations

import sys
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from dscope.retrieval.text import SiglipTextEncoder, extract_text_embedding


def test_text_embedding_extractor_supports_transformers_pooling_outputs() -> None:
    pooled = torch.randn(2, 4)
    assert torch.equal(extract_text_embedding(SimpleNamespace(pooler_output=pooled)), pooled)
    hidden = torch.randn(2, 3, 4)
    assert torch.allclose(
        extract_text_embedding(SimpleNamespace(last_hidden_state=hidden)),
        hidden.mean(dim=1),
    )
    assert torch.equal(extract_text_embedding((torch.zeros(3), pooled)), pooled)
    with pytest.raises(TypeError, match="could not extract"):
        extract_text_embedding(object())


class _Inputs(dict[str, Any]):
    def to(self, device: torch.device) -> _Inputs:
        self["device"] = device
        return self


def test_siglip_text_encoder_loads_lazily_and_returns_raw_pooled_features(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: dict[str, Any] = {}

    class FakeProcessor:
        @classmethod
        def from_pretrained(cls, model_id: str, **kwargs: Any) -> FakeProcessor:
            calls["processor"] = (model_id, kwargs)
            return cls()

        def __call__(self, *, text: list[str], padding: str, return_tensors: str) -> _Inputs:
            calls["padding"] = (text, padding, return_tensors)
            return _Inputs(input_ids=torch.tensor([[1, 2]]))

    class FakeModel:
        training = True

        @classmethod
        def from_pretrained(cls, model_id: str, **kwargs: Any) -> FakeModel:
            calls["model"] = (model_id, kwargs)
            return cls()

        def to(self, device: torch.device) -> FakeModel:
            return self

        def train(self, mode: bool) -> FakeModel:
            self.training = mode
            return self

        def get_text_features(self, **inputs: Any) -> Any:
            return SimpleNamespace(pooler_output=torch.tensor([[3.0, 4.0]], dtype=torch.float64))

    fake_transformers = SimpleNamespace(AutoModel=FakeModel, AutoProcessor=FakeProcessor)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    encoder = SiglipTextEncoder(model_id="example/siglip", revision="r" * 40, cache_dir="hf", local_files_only=True)
    assert not calls

    embedding = encoder("red dress")

    assert embedding.dtype == torch.float32
    assert embedding.tolist() == [3.0, 4.0]
    assert calls["padding"] == (["red dress"], "max_length", "pt")
    expected = {"revision": "r" * 40, "cache_dir": "hf", "local_files_only": True}
    assert calls["processor"] == ("example/siglip", expected)
    assert calls["model"] == ("example/siglip", expected)
    assert encoder._model is not None and encoder._model.training is False
