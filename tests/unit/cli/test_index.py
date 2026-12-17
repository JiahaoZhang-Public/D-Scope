"""``dscope index build`` and ``dscope evidence finalize``."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import yaml

from dscope.cli import main
from dscope.hub.digest import sha256_file
from dscope.index import build
from dscope.index.index import FeatureIndex
from dscope.sae.base import SAEType


def test_bare_index_group_prints_its_help(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["index"]) == 0
    assert "build" in capsys.readouterr().out


def test_index_build_writes_a_loadable_index(
    tmp_path: Path,
    activation_cache: Path,
    sae_checkpoint: Callable[[SAEType, str], Path],
    fake_visual_encoder: Any,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(build, "build_visual_encoder", fake_visual_encoder)
    checkpoint = sae_checkpoint("topk", "toy")
    output = tmp_path / "index"

    code = main(
        [
            "index",
            "build",
            "--cache-manifest",
            str(activation_cache),
            "--unit-id",
            "toy",
            "--checkpoint",
            str(checkpoint),
            "--checkpoint-sha256",
            sha256_file(checkpoint),
            "--output",
            str(output),
            "--top-units",
            "3",
            "--device",
            "cpu",
            "--encoder-revision",
            "e" * 40,
        ]
    )

    assert code == 0
    printed = yaml.safe_load(capsys.readouterr().out)
    expected_encoder = {"model": "google/siglip2-so400m-patch16-384", "revision": "e" * 40, "precision": "bf16"}
    assert printed["encoder"] == expected_encoder
    index = FeatureIndex.load(output / "manifest.json", expected_unit_id="toy")
    assert index.encoder_revision == "e" * 40


def test_evidence_finalize_requires_a_shard(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as excinfo:
        main(["evidence", "finalize", "--output", "x"])
    assert excinfo.value.code == 2
    assert "--shard" in capsys.readouterr().err
