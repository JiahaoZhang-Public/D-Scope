"""``dscope suppress``."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from dscope.applications.suppression import runner
from dscope.cli import main

ROOT = Path(__file__).resolve().parents[3]
CONFIGS = ROOT / "configs" / "paper" / "style_suppression"
DATA = ROOT / "paper" / "data"


def test_suppress_help_lists_every_command(capsys: pytest.CaptureFixture[str]) -> None:
    assert main([]) == 0
    assert "suppress" in capsys.readouterr().out
    assert main(["suppress"]) == 0
    output = capsys.readouterr().out
    for command in ("plan", "generate", "evaluate", "aggregate", "fetch-prompts", "classifier"):
        assert command in output
    assert main(["suppress", "classifier"]) == 0
    output = capsys.readouterr().out
    for command in ("plan", "generate", "prepare", "train", "evaluate"):
        assert command in output


def test_plan_prints_the_campaign_counts(capsys: pytest.CaptureFixture[str]) -> None:
    assert (
        main(["suppress", "plan", "--config", str(CONFIGS / "common10.yaml"), "--units", str(CONFIGS / "units.yaml")])
        == 0
    )

    counts = json.loads(capsys.readouterr().out)
    assert counts["generated_images"] == 264_880


def test_generate_keeps_the_legacy_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    def run_generation(config: Any, units: Any, **kwargs: Any) -> int:
        captured.update(kwargs, units=len(units))
        return 0

    monkeypatch.setattr(runner, "run_generation", run_generation)
    argv = [
        "suppress",
        "generate",
        "--config",
        str(CONFIGS / "common10.yaml"),
        "--units",
        str(CONFIGS / "units.yaml"),
        "--checkpoints-root",
        "ckpt",
        "--output",
        "run",
        "--stage",
        "interventions",
        "--model",
        "nitro",
        "--unit-ids",
        "a",
        "b",
        "--target-styles",
        "Mosaic",
        "--limit-units",
        "1",
        "--smoke",
        "--local-files-only",
    ]

    assert main(argv) == 0
    assert captured["units"] == 30
    assert captured["stage"] == "interventions"
    assert captured["model"] == "nitro"
    assert captured["resource_root"] is None
    assert captured["unit_ids"] == ["a", "b"]
    assert captured["requested_target_styles"] == ["Mosaic"]
    assert captured["limit_units"] == 1
    assert captured["smoke"] and captured["local_files_only"]


def test_evaluation_can_write_metrics_outside_the_image_run(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}
    monkeypatch.setattr(runner, "evaluate_full", lambda config, units, **kwargs: captured.update(kwargs) or 0)
    argv = [
        "suppress",
        "evaluate",
        "--stage",
        "full",
        "--config",
        str(CONFIGS / "common10.yaml"),
        "--units",
        str(CONFIGS / "units.yaml"),
        "--output",
        "image-run",
        "--metrics-output",
        "matched-metrics",
        "--style-classifier",
        "style.pt",
        "--object-classifier",
        "object.pt",
    ]

    assert main(argv) == 0
    assert captured["output"] == "image-run"
    assert captured["metrics_output"] == "matched-metrics"
    assert captured["batch_size"] == 32


def test_full_evaluation_requires_units() -> None:
    argv = ["suppress", "evaluate", "--stage", "full", "--config", str(CONFIGS / "common10.yaml")]
    argv += ["--output", "run", "--style-classifier", "s.pt", "--object-classifier", "o.pt"]

    with pytest.raises(SystemExit, match="requires --units"):
        main(argv)


def test_aggregate_rebuilds_the_paper_selection(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    argv = [
        "suppress",
        "aggregate",
        "--summary",
        str(DATA / "style_suppression_summary.csv"),
        "--output",
        str(tmp_path),
    ]
    argv += ["--baseline-gate", f"sana={DATA / 'style_suppression_baseline_gate_sana.json'}"]
    argv += ["--baseline-gate", f"nitro={DATA / 'style_suppression_baseline_gate_nitro.json'}"]

    assert main(argv) == 0

    printed = json.loads(capsys.readouterr().out)
    assert printed["selected"] == {
        "nitro": "nitro_1_pixart_0.6b__layer_14__mean_center_mean__jumprelu",
        "sana": "sana_sprint_0.6b__layer_14__none__topk",
    }
    assert {path.name for path in tmp_path.iterdir()} == {
        "per_style.csv",
        "per_sae.csv",
        "configurations.csv",
        "metrics.json",
    }


def test_aggregate_rejects_a_malformed_gate() -> None:
    argv = ["suppress", "aggregate", "--summary", "s.csv", "--output", "out", "--baseline-gate", "sana"]

    with pytest.raises(SystemExit, match="MODEL=PATH"):
        main(argv)


def test_classifier_train_accepts_explicit_epoch_checkpoints(monkeypatch: pytest.MonkeyPatch) -> None:
    from dscope.applications.suppression import classifier

    captured: dict[str, Any] = {}
    monkeypatch.setattr(classifier, "train_classifier", lambda config, **kwargs: captured.update(kwargs) or 0)
    argv = ["suppress", "classifier", "train", "--config", str(CONFIGS / "classifier.yaml"), "--output", "run"]
    argv += ["--model", "nitro", "--save-epochs", "4", "7", "--wandb-mode", "disabled"]

    assert main(argv) == 0
    assert captured["save_epochs"] == [4, 7]
    assert captured["wandb_mode"] == "disabled"
    assert captured["model"] == "nitro"


def test_fetch_prompts_prints_the_verified_root(
    unlearncanvas_resources: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["suppress", "fetch-prompts", "--resource-root", str(unlearncanvas_resources)]) == 0
    assert capsys.readouterr().out.strip() == str(unlearncanvas_resources)
