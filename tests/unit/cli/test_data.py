"""``dscope data prepare-prompts``."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from dscope.cli import main


def test_bare_data_group_prints_its_help(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["data"]) == 0
    output = capsys.readouterr().out
    assert "usage: dscope data" in output
    assert "prepare-prompts" in output


def test_prepare_prompts_rejects_unknown_arguments(tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as excinfo:
        main(["data", "prepare-prompts", "--output", str(tmp_path / "p.jsonl"), "--train.lr", "1"])
    assert excinfo.value.code == 2


def test_prepare_prompts_writes_the_corpus_and_its_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    calls: list[dict[str, Any]] = []

    def fake_load_dataset(name: str, **kwargs: Any) -> list[dict[str, str]]:
        calls.append({"name": name, **kwargs})
        return [{"TEXT": f"prompt {index}"} for index in range(5)]

    monkeypatch.setattr("datasets.load_dataset", fake_load_dataset)
    output = tmp_path / "data" / "prompts.jsonl"

    code = main(
        [
            "data",
            "prepare-prompts",
            "--revision",
            "b" * 40,
            "--columns",
            "TEXT",
            "--prompt-column",
            "TEXT",
            "--limit",
            "3",
            "--no-streaming",
            "--output",
            str(output),
        ]
    )

    assert code == 0
    assert capsys.readouterr().out.strip() == f"wrote 3 prompts to {output}"
    assert calls == [
        {
            "name": "laion/relaion-coco",
            "split": "train",
            "revision": "b" * 40,
            "streaming": False,
            "token": None,
            "columns": ["TEXT"],
        }
    ]
    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert rows == [{"id": str(index), "prompt": f"prompt {index}"} for index in range(3)]
    manifest = json.loads((tmp_path / "data" / "prompts.jsonl.manifest.json").read_text(encoding="utf-8"))
    assert (manifest["prompt_column"], manifest["columns"], manifest["limit"]) == ("TEXT", ["TEXT"], 3)
