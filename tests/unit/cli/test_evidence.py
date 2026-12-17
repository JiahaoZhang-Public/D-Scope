"""``dscope evidence cache | collect | export-calibration``."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import yaml

from dscope.cli import main
from dscope.evidence import catalog
from dscope.hub.digest import sha256_file
from dscope.sae.base import SAEType


def test_bare_evidence_group_prints_its_help(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["evidence"]) == 0
    output = capsys.readouterr().out
    assert "usage: dscope evidence" in output
    for command in ("cache", "collect", "export-calibration"):
        assert command in output


def test_evidence_collect_requires_an_encoder_revision(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as excinfo:
        main(["evidence", "collect", "--cache-manifest", "m", "--unit-id", "u", "--checkpoint", "c"])
    assert excinfo.value.code == 2
    assert "--encoder-revision" in capsys.readouterr().err


def test_evidence_collect_builds_a_shard_with_the_siglip2_mapping(
    tmp_path: Path,
    activation_cache: Path,
    sae_checkpoint: Callable[[SAEType, str], Path],
    fake_visual_encoder: Any,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    configs: list[Any] = []

    def build(config: Any) -> Any:
        configs.append(config)
        return fake_visual_encoder(config)

    monkeypatch.setattr(catalog, "build_visual_encoder", build)
    checkpoint = sae_checkpoint("jumprelu", "toy")
    output = tmp_path / "shard"

    code = main(
        [
            "evidence",
            "collect",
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
            "--feature-start",
            "0",
            "--feature-end",
            "16",
            "--top-units",
            "3",
            "--device",
            "cpu",
            "--encoder-revision",
            "d" * 40,
        ]
    )

    assert code == 0
    printed = yaml.safe_load(capsys.readouterr().out)
    assert printed["feature_end"] == 16
    assert printed["encoder"]["model"] == "google/siglip2-so400m-patch16-384"
    assert (output / "COMPLETE.json").is_file()
    (config,) = configs
    assert (config.name, config.pooling, config.input_size, config.precision) == (
        "siglip2_so400m",
        "image_features",
        384,
        "bf16",
    )
    assert (config.processor_backend, config.batch_size, config.device) == ("pil", 64, "cpu")


def test_evidence_export_calibration(
    tmp_path: Path, activation_cache: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    output = tmp_path / "calibration"
    code = main(["evidence", "export-calibration", "--cache-manifest", str(activation_cache), "--output", str(output)])

    assert code == 0
    assert yaml.safe_load(capsys.readouterr().out)["files"] == ["calibration-00000.parquet"]
