"""Prompt-corpus materialization (ported from the legacy ``scripts/prepare_laion_coco_prompts.py`` tests)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from dscope.data.laion_coco import iter_prompt_rows, prepare_from_huggingface, select_prompt, write_prompt_jsonl


def test_select_prompt_prefers_requested_column() -> None:
    row = {"TEXT": "generic caption", "caption": "specific caption"}
    assert select_prompt(row, "caption") == "specific caption"
    assert select_prompt(row) == "generic caption"
    with pytest.raises(KeyError, match="no prompt column"):
        select_prompt({"TEXT": ""})


def test_write_prompt_jsonl_normalizes_rows(tmp_path: Path) -> None:
    rows = [
        {"key": "abc", "TEXT": "a dog on the beach"},
        {"key": "def", "caption": "a cat near a tree"},
        {"TEXT": "a café in Zürich"},
    ]
    output = tmp_path / "prompts.jsonl"

    count = write_prompt_jsonl(iter_prompt_rows(rows, prompt_column=None, limit=None), output)

    written = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert count == 3
    assert written == [
        {"id": "abc", "prompt": "a dog on the beach"},
        {"id": "def", "prompt": "a cat near a tree"},
        {"id": "2", "prompt": "a café in Zürich"},
    ]
    assert "café" in output.read_text(encoding="utf-8")  # ensure_ascii=False, as in the legacy script
    with pytest.raises(ValueError, match="no prompt rows"):
        write_prompt_jsonl(iter_prompt_rows(rows, prompt_column=None, limit=0), tmp_path / "empty.jsonl")


def test_prepare_from_huggingface_passes_column_projection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    def fake_load_dataset(*args: Any, **kwargs: Any) -> list[dict[str, str]]:
        captured["args"] = args
        captured["kwargs"] = kwargs
        return [{"key": "abc", "TEXT": "a dog on the beach"}, {"key": "def", "TEXT": "a cat"}]

    monkeypatch.setattr("datasets.load_dataset", fake_load_dataset)
    output = tmp_path / "prompts.jsonl"

    count = prepare_from_huggingface(
        output=output,
        dataset="fake/dataset",
        revision="a" * 40,
        columns=["key", "TEXT"],
        limit=1,
    )

    assert count == 1
    assert captured["args"] == ("fake/dataset",)
    assert captured["kwargs"] == {
        "split": "train",
        "revision": "a" * 40,
        "streaming": True,
        "token": None,
        "columns": ["key", "TEXT"],
    }
    manifest = json.loads(output.with_suffix(".jsonl.manifest.json").read_text(encoding="utf-8"))
    assert manifest == {
        "record_schema": "prompt-dataset-manifest.v1",
        "dataset": "fake/dataset",
        "revision": "a" * 40,
        "split": "train",
        "streaming": True,
        "prompt_column": None,
        "columns": ["key", "TEXT"],
        "limit": 1,
        "row_count": 1,
        "output_file": "prompts.jsonl",
        "output_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
    }
