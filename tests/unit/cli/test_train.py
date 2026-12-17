"""``dscope train run`` and ``dscope train multi``."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from dscope.cli import main
from dscope.config import save_config
from dscope.sae.checkpoint import load_checkpoint

EXAMPLE_CONFIG = Path(__file__).resolve().parents[3] / "examples" / "configs" / "minimal_train.yaml"


def test_root_help_lists_train(capsys: pytest.CaptureFixture[str]) -> None:
    assert main([]) == 0
    assert "train" in capsys.readouterr().out


def test_bare_train_group_prints_its_help(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["train"]) == 0
    output = capsys.readouterr().out
    assert "usage: dscope train" in output
    assert "run" in output
    assert "multi" in output


def test_root_rejects_unknown_arguments() -> None:
    with pytest.raises(SystemExit) as excinfo:
        main(["--train.lr", "1e-4"])
    assert excinfo.value.code == 2


def test_train_run_dry_run_applies_dotted_overrides(capsys: pytest.CaptureFixture[str]) -> None:
    code = main(
        [
            "train",
            "run",
            "--config",
            str(EXAMPLE_CONFIG),
            "--dry-run",
            "--train.lr",
            "3e-4",
            "--sae.top_k=4",
            "--resume-from",
            "checkpoints/last.pt",
        ]
    )

    output = capsys.readouterr().out
    assert code == 0
    assert "'lr': 0.0003" in output
    assert "'top_k': 4" in output
    assert "'resume_from': 'checkpoints/last.pt'" in output


def test_train_run_trains_the_minimal_example(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"

    assert main(["train", "run", "--config", str(EXAMPLE_CONFIG), "--output-dir", str(run_dir)]) == 0

    final_metrics = json.loads((run_dir / "final_metrics.json").read_text(encoding="utf-8"))
    loaded = load_checkpoint(run_dir / "checkpoints" / "sae_checkpoint.pt")
    assert final_metrics["step"] == 20
    assert loaded.sae.config.input_dim == 32
    assert loaded.sae.config.n_features == 128


def test_train_multi_dry_run_prints_resolved_plan(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    config_path = tmp_path / "multi.yaml"
    save_config(
        {
            "activation_pipeline": {"buffer_tokens": 16},
            "sae_unit_defaults": {"activation": {"hook": "output"}, "training": {"steps": 2, "batch_size_tokens": 8}},
            "sae_units": [{"id": "layer_00", "activation": {"layer": 0}}],
        },
        config_path,
    )

    assert main(["train", "multi", "--config", str(config_path), "--dry-run", "--logging.local_every_steps", "5"]) == 0

    plan = json.loads(capsys.readouterr().out)
    assert plan["logging"]["local_every_steps"] == 5
    assert plan["sae_units"][0]["activation"] == {"layer": 0, "hook": "block_output"}
