"""``dscope retrieve``."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import save_file

from dscope.cli import main
from dscope.cli import retrieve as retrieve_cli

ENCODED = {
    "red dress": torch.tensor([3.0, 1.0, 0.0]),
    "dress": torch.tensor([0.0, 1.0, 0.0]),
}


class _FakeTextEncoder:
    instances: list[dict[str, Any]] = []

    def __init__(self, **kwargs: Any) -> None:
        self.instances.append(kwargs)

    def __call__(self, text: str) -> torch.Tensor:
        return ENCODED[text]


def _index(tmp_path: Path) -> Path:
    payload = tmp_path / "index.safetensors"
    embeddings = torch.nn.functional.normalize(torch.tensor([[1.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]), dim=1)
    save_file({"feature_ids": torch.tensor([5, 8, 2]), "visual_embeddings": embeddings}, str(payload))
    manifest = tmp_path / "manifest.json"
    body = {
        "record_schema": "e303-feature-index.v1",
        "unit_id": "unit-a",
        "checkpoint_sha256": "a" * 64,
        "encoder": {"model": "example/siglip", "revision": "b" * 40},
        "payload": {"path": payload.name, "sha256": hashlib.sha256(payload.read_bytes()).hexdigest()},
    }
    manifest.write_text(json.dumps(body), encoding="utf-8")
    return manifest


@pytest.fixture(autouse=True)
def _fake_encoder(monkeypatch: pytest.MonkeyPatch) -> None:
    _FakeTextEncoder.instances.clear()
    monkeypatch.setattr(retrieve_cli, "SiglipTextEncoder", _FakeTextEncoder)
    # `--device auto` resolves to CPU unless a test says otherwise, also on machines with a GPU.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


def test_retrieve_direct_query_ranks_features(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    manifest = _index(tmp_path)

    code = main(["retrieve", "--index", str(manifest), "--query", " red dress ", "--top-k", "2"])

    assert code == 0
    result = json.loads(capsys.readouterr().out)
    assert (result["query"], result["strategy"], result["base"]) == ("red dress", "direct", None)
    assert [row["feature_id"] for row in result["matches"]] == [8, 5]
    assert result["matches"][0]["score"] == pytest.approx(3.0 / 10**0.5)
    assert _FakeTextEncoder.instances == [
        {
            "model_id": "example/siglip",
            "revision": "b" * 40,
            "device": "cpu",
            "cache_dir": None,
            "local_files_only": False,
        }
    ]


def test_retrieve_contrastive_query_subtracts_the_base(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    manifest = _index(tmp_path)

    code = main(["retrieve", "--index", str(manifest), "--query", "red dress", "--contrastive", "dress"])

    assert code == 0
    result = json.loads(capsys.readouterr().out)
    assert (result["query"], result["strategy"], result["base"]) == ("red dress - dress", "contrastive", "dress")
    assert result["matches"] == [{"rank": 1, "feature_id": 8, "score": pytest.approx(1.0)}]


def test_retrieve_checks_the_index_binding(tmp_path: Path) -> None:
    manifest = _index(tmp_path)
    with pytest.raises(ValueError, match="different SAE unit"):
        main(["retrieve", "--index", str(manifest), "--query", "red dress", "--unit-id", "unit-b"])


@pytest.mark.parametrize(("cuda", "expected"), [(False, "cpu"), (True, "cuda")])
def test_retrieve_encodes_on_cuda_when_available_by_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cuda: bool, expected: str
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)

    assert main(["retrieve", "--index", str(_index(tmp_path)), "--query", "red dress"]) == 0
    assert _FakeTextEncoder.instances[-1]["device"] == expected


def test_retrieve_keeps_an_explicit_device(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    assert main(["retrieve", "--index", str(_index(tmp_path)), "--query", "red dress", "--device", "cpu"]) == 0
    assert _FakeTextEncoder.instances[-1]["device"] == "cpu"


@pytest.mark.parametrize(
    ("flags", "message"),
    [
        (["--query", "red dress", "--contrastive", ""], "--contrastive BASE must not be empty"),
        (["--query", "red dress", "--contrastive", "  "], "--contrastive BASE must not be empty"),
        (["--query", " "], "--query must not be empty"),
    ],
)
def test_retrieve_rejects_empty_query_texts(tmp_path: Path, flags: list[str], message: str) -> None:
    with pytest.raises(SystemExit, match=message):
        main(["retrieve", "--index", str(_index(tmp_path)), *flags])
    assert _FakeTextEncoder.instances == []
