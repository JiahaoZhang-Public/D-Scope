"""Token-grid masking helpers and the SAM 3 masker's construction."""

from __future__ import annotations

import sys
from types import SimpleNamespace
from typing import Any

import pytest
from PIL import Image

from dscope.steering.masks import Sam3Masker, mask_image_to_token_mask, resolve_token_grid


def test_resolve_token_grid_infers_square() -> None:
    assert resolve_token_grid(16, "auto") == (4, 4)


def test_resolve_token_grid_parses_height_x_width() -> None:
    assert resolve_token_grid(6, "2x3") == (2, 3)


def test_resolve_token_grid_rejects_mismatch() -> None:
    with pytest.raises(ValueError):
        resolve_token_grid(5, "auto")


def test_mask_image_to_token_mask_downsamples_left_half() -> None:
    image = Image.new("L", (4, 4), 0)
    for x in range(2):
        for y in range(4):
            image.putpixel((x, y), 255)
    # 2x2 token grid, row-major: left column tokens True, right column False.
    mask = mask_image_to_token_mask(image, token_count=4)
    assert mask.tolist() == [True, False, True, False]


class _FakeModel:
    """Stand-in for ``Sam3Model``: records ``from_pretrained`` calls (the masker switches it to inference mode)."""

    calls: list[tuple[str, str, dict[str, Any]]] = []

    @classmethod
    def from_pretrained(cls, model_id: str, **kwargs: Any) -> _FakeModel:
        cls.calls.append(("model", model_id, kwargs))
        return cls()

    def to(self, device: Any) -> _FakeModel:
        self.device = device
        return self

    def train(self, mode: bool = True) -> _FakeModel:
        self.training = mode
        return self


class _FakeProcessor:
    @classmethod
    def from_pretrained(cls, model_id: str, **kwargs: Any) -> _FakeProcessor:
        _FakeModel.calls.append(("processor", model_id, kwargs))
        return cls()


def _install_fake_sam3(monkeypatch: pytest.MonkeyPatch) -> None:
    _FakeModel.calls = []
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(Sam3Model=_FakeModel, Sam3Processor=_FakeProcessor),
    )


def test_sam3_masker_passes_immutable_revision(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGINGFACE_HUB_TOKEN", raising=False)
    _install_fake_sam3(monkeypatch)

    masker = Sam3Masker(
        device="cpu",
        config={"model_id": "org/sam3", "revision": "immutable-revision"},
    )

    assert _FakeModel.calls == [
        ("model", "org/sam3", {"revision": "immutable-revision"}),
        ("processor", "org/sam3", {"revision": "immutable-revision"}),
    ]
    assert masker.model.training is False


def test_sam3_masker_rejects_invalid_threshold(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_fake_sam3(monkeypatch)

    with pytest.raises(ValueError, match="detection threshold"):
        Sam3Masker(device="cpu", config={"threshold": 1.1})


def test_sam3_masker_explains_missing_sam3_classes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace())

    with pytest.raises(ImportError, match=r"\[sam3\]"):
        Sam3Masker(device="cpu")
