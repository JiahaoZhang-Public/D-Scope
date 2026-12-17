"""``dscope steer``."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from dscope.cli import main
from dscope.cli import steer as steer_cli


def test_root_help_lists_steer(capsys: pytest.CaptureFixture[str]) -> None:
    assert main([]) == 0
    assert "steer" in capsys.readouterr().out


def test_steer_help_lists_the_legacy_flags(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as excinfo:
        main(["steer", "--help"])
    assert excinfo.value.code == 0
    output = capsys.readouterr().out
    for flag in (
        "--config",
        "--sae",
        "--feature",
        "--alpha",
        "--alpha-scale",
        "--prompt",
        "--prompt-file",
        "--output-dir",
        "--model-checkpoint",
        "--layer",
        "--hook-name",
        "--seed",
        "--image-format",
        "--no-baseline",
        "--allow-normalized-direction",
    ):
        assert flag in output


def test_steer_passes_arguments_and_overrides_to_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    config_path = tmp_path / "steer.yaml"
    config_path.write_text("model:\n  type: toy\nruntime:\n  device: cuda\n", encoding="utf-8")
    calls: list[tuple[dict[str, Any], dict[str, Any]]] = []

    def fake_run(config: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        calls.append((config, kwargs))
        return {"image_count": 2}

    monkeypatch.setattr(steer_cli, "run_decoder_direction_steering", fake_run)

    code = main(
        [
            "steer",
            "--config",
            str(config_path),
            "--sae",
            "runs/sae",
            "--feature",
            "7",
            "--alpha",
            "0.5",
            "--alpha",
            "-1",
            "--prompt",
            "a red dress",
            "--output-dir",
            str(tmp_path / "out"),
            "--no-baseline",
            "--runtime.device=cpu",
        ]
    )

    assert code == 0
    assert json.loads(capsys.readouterr().out) == {"image_count": 2}
    config, kwargs = calls[0]
    assert config["runtime"]["device"] == "cpu"
    assert kwargs["checkpoint_path"] == "runs/sae"
    assert kwargs["feature_id"] == 7
    assert kwargs["alphas"] == [0.5, -1.0]
    assert kwargs["prompts"] == ["a red dress"]
    assert kwargs["save_baseline"] is False
    assert kwargs["alpha_scale"] == "raw"
    assert kwargs["allow_normalized_direction"] is False
    assert kwargs["image_format"] == "png"


PROTOCOL = {
    "experiment": {"layer": 14, "hook_mode": "block_output"},
    "retrieval": {"encoder": {"model": "example/siglip", "revision": "b" * 40}},
    "model_environments": [
        {
            "id": "toy",
            "family": "sana",
            "adapter": "toy",
            "checkpoint": "toy/model",
            "revision": "r" * 40,
            "inference_steps": 2,
            "guidance_scale": 0.0,
            "fixed_batch_size": 4,
            "token_grid": [2, 2],
        }
    ],
}


def _paper_inputs(tmp_path: Path) -> list[str]:
    protocol = tmp_path / "protocol.yaml"
    protocol.write_text(json.dumps(PROTOCOL), encoding="utf-8")
    record = tmp_path / "rms.json"
    record.write_text(
        json.dumps(
            {
                "record_schema": "e303-run1-residual-rms.v1",
                "environment_id": "toy",
                "layer": 14,
                "hook_mode": "block_output",
                "hook_invocations_per_generation": 2,
                "inference": {"num_inference_steps": 2, "guidance_scale": 0.0},
                "residual_rms_l2_by_step": [3.0, 4.0],
            }
        ),
        encoding="utf-8",
    )
    return ["--protocol", str(protocol), "--environment", "toy", "--residual-rms", str(record)]


def test_steer_paper_mode_resolves_the_environment_and_calibration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    calls: list[tuple[Any, dict[str, Any]]] = []

    def fake_run(environment: Any, **kwargs: Any) -> dict[str, Any]:
        calls.append((environment, kwargs))
        return {"image_count": 1}

    monkeypatch.setattr(steer_cli, "run_relative_l2_steering", fake_run)
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)

    code = main(
        [
            "steer",
            *_paper_inputs(tmp_path),
            "--sae",
            "runs/sae",
            "--query",
            "red dress",
            "--contrastive",
            "dress",
            "--index",
            "catalog/unit",
            "--rho",
            "0.3",
            "--rho",
            "0.5",
            "--prompt",
            "a woman in a dress",
            "--mask",
            "mask.png",
            "--output-dir",
            str(tmp_path / "out"),
        ]
    )

    assert code == 0
    assert json.loads(capsys.readouterr().out) == {"image_count": 1}
    ((environment, kwargs),) = calls
    assert (environment.environment_id, environment.model_config["device"], environment.token_grid) == (
        "toy",
        "cpu",
        (2, 2),
    )
    assert (kwargs["layer"], kwargs["hook_mode"]) == (14, "block_output")
    assert kwargs["residual_rms_by_step"] == [3.0, 4.0]
    assert kwargs["rhos"] == [0.3, 0.5]
    assert kwargs["seed"] == 0
    assert kwargs["feature_id"] is None
    assert kwargs["query"] == steer_cli.FeatureQuery(text="red dress", index_path="catalog/unit", base="dress")
    assert kwargs["mask_path"] == "mask.png"
    assert kwargs["prompts"] == ["a woman in a dress"]
    assert kwargs["retrieval_encoder"] == PROTOCOL["retrieval"]["encoder"]


@pytest.mark.parametrize(
    ("flags", "message"),
    [
        (["--feature", "3"], "give --rho"),
        (["--feature", "3", "--rho", "0.1", "--alpha", "1"], "give --rho"),
        (["--feature", "3", "--rho", "0.1", "--config", "c.yaml"], "--config belong to the legacy --alpha mode"),
        (["--feature", "3", "--rho", "0.1", "--alpha-scale", "raw"], "--alpha-scale belong to the legacy"),
        (["--feature", "3", "--rho", "0.1", "--train.lr", "1"], "paper mode takes no config overrides"),
        (["--rho", "0.1"], "--feature ID or --query TEXT"),
        (["--feature", "3", "--query", "red dress", "--index", "i", "--rho", "0.1"], "--feature ID or --query"),
        (["--query", "red dress", "--rho", "0.1"], "--query requires --index"),
        (["--query", "red dress", "--index", "i", "--contrastive", " ", "--rho", "0.1"], "must not be empty"),
        (["--feature", "3", "--contrastive", "dress", "--rho", "0.1"], "apply to --query"),
    ],
)
def test_steer_paper_mode_rejects_invalid_flags(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], flags: list[str], message: str
) -> None:
    with pytest.raises(SystemExit) as excinfo:
        main(["steer", *_paper_inputs(tmp_path), "--sae", "s.pt", "--prompt", "p", "--output-dir", "o", *flags])
    assert excinfo.value.code == 2
    assert message in capsys.readouterr().err


@pytest.mark.parametrize(
    ("flags", "message"),
    [
        (["--protocol", "p.yaml", "--environment", "e"], "paper mode requires --protocol and --residual-rms"),
        (["--protocol", "p.yaml", "--residual-rms", "r.json"], "requires --environment or --run-config"),
        (
            ["--protocol", "p.yaml", "--residual-rms", "r.json", "--run-config", "run.yaml"],
            "--run-config requires --family",
        ),
    ],
)
def test_steer_paper_mode_requires_an_environment_and_calibration(
    capsys: pytest.CaptureFixture[str], flags: list[str], message: str
) -> None:
    with pytest.raises(SystemExit) as excinfo:
        main(["steer", "--sae", "s.pt", "--feature", "3", "--rho", "0.1", "--prompt", "p", "--output-dir", "o", *flags])
    assert excinfo.value.code == 2
    assert message in capsys.readouterr().err


@pytest.mark.parametrize("flag", [["--mask", "m.png"], ["--residual-rms", "r.json"], ["--device", "cpu"]])
def test_steer_legacy_mode_rejects_paper_flags(capsys: pytest.CaptureFixture[str], flag: list[str]) -> None:
    with pytest.raises(SystemExit) as excinfo:
        main(
            ["steer", "--config", "c.yaml", "--sae", "s", "--feature", "1", "--alpha", "1", "--output-dir", "o", *flag]
        )
    assert excinfo.value.code == 2
    assert "belong to the paper --rho mode" in capsys.readouterr().err


def test_steer_legacy_mode_requires_config_and_feature(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as excinfo:
        main(["steer", "--sae", "s", "--alpha", "1", "--output-dir", "o"])
    assert excinfo.value.code == 2
    assert "legacy mode requires --config and --feature" in capsys.readouterr().err


def test_steer_help_labels_the_two_modes(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        main(["steer", "--help"])
    output = capsys.readouterr().out
    assert "paper mode: relative-L2 strength rho * R(t)" in output
    assert "legacy mode: fixed alpha on every token" in output
    assert "not the paper's strength" in output
