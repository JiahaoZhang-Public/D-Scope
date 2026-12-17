"""``dscope train expand-units`` and ``dscope train sparsity-search``."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest

from dscope.cli import main

PROTOCOL = Path(__file__).resolve().parents[3] / "configs" / "paper" / "dictionaries" / "protocol.yaml"


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path: Path, value: Any) -> Path:
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def _summaries(units: list[dict[str, Any]], *, scale: float = 1.0, only: tuple[str, ...] = ()) -> dict[str, Any]:
    """Synthetic monotone responses; L0 is multiplied by ``scale`` (for the ``only`` normalizations, if given)."""
    summaries = {}
    for unit in units:
        sae = unit["sae"]
        coefficient = float(sae["sparsity_coefficient"])
        if sae["type"] == "vanilla_l1":
            l0 = 80.0 * (coefficient / 3e-3) ** -0.7
        else:
            l0 = 80.0 * (float(sae["jumprelu_initial_l0"]) / 150.0) ** 0.6 * (coefficient / 1e-3) ** -0.1
        if not only or unit["normalization_id"] in only:
            l0 *= scale
        summaries[unit["id"]] = {
            "final_validation_step": 20_000,
            "final_validation_mean_l0": l0,
            "final_validation_mse": 1.0 / math.sqrt(l0),
        }
    return summaries


def test_train_help_lists_the_dictionary_commands(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["train"]) == 0
    output = capsys.readouterr().out
    assert "expand-units" in output
    assert "sparsity-search" in output
    assert main(["train", "sparsity-search"]) == 0
    output = capsys.readouterr().out
    for command in ("grid", "grid-select", "trials", "select", "propose"):
        assert command in output


def test_expand_units_writes_jobs_that_train_multi_accepts(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "jobs"

    assert (
        main(["train", "expand-units", "--protocol", str(PROTOCOL), "--out", str(out), "--prompt-path", "p.jsonl"]) == 0
    )

    written = capsys.readouterr().out.split()
    assert len(written) == 5
    manifest = _read(out / "manifest.json")
    assert manifest["unit_count"] == 150
    assert sum(len(ids) for ids in manifest["jobs"].values()) == 150
    job = out / "nitro_1_pixart_0.6b__layers_02_08_20_26.yaml"
    assert main(["train", "multi", "--config", str(job), "--dry-run"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert len(plan["sae_units"]) == 60
    assert plan["activation_pipeline"]["prompt_batch_size"] == 12
    with pytest.raises(FileExistsError):
        main(["train", "expand-units", "--protocol", str(PROTOCOL), "--out", str(out)])


def test_expand_units_rejects_overrides(tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as excinfo:
        main(["train", "expand-units", "--protocol", str(PROTOCOL), "--out", str(tmp_path / "x"), "--train.lr", "1"])
    assert excinfo.value.code == 2
    assert not (tmp_path / "x").exists()


@pytest.mark.parametrize(
    "command",
    [
        ["grid", "--protocol", str(PROTOCOL)],
        ["grid-select", "--units", "u.json", "--summaries", "s.json"],
        ["trials", "--units", "u.json", "--summaries", "s.json"],
        ["select", "--layers", "14"],
        ["propose", "--stage", "layer14-round1"],
    ],
)
def test_sparsity_search_steps_reject_unknown_arguments_with_exit_code_2(
    command: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as excinfo:
        main(["train", "sparsity-search", *command, "--train.lr", "1"])
    assert excinfo.value.code == 2
    assert "unrecognized arguments: --train.lr 1" in capsys.readouterr().err


def test_grid_stage_round_trip(tmp_path: Path) -> None:
    grid = tmp_path / "grid.json"
    assert main(["train", "sparsity-search", "grid", "--protocol", str(PROTOCOL), "--out", str(grid)]) == 0
    units = _read(grid)
    assert len(units) == 500
    summaries = _write(tmp_path / "summaries.json", _summaries(units))

    results = tmp_path / "results.json"
    command = ["train", "sparsity-search", "grid-select", "--units", str(grid), "--summaries", str(summaries)]
    assert main([*command, "--out", str(results)]) == 0

    aggregate = _read(results)
    assert aggregate["candidate_count"] == 500
    assert aggregate["selection_count"] == 100
    assert aggregate["unmatched_count"] + sum(row["status"] == "selected" for row in aggregate["selections"]) == 100

    selections = tmp_path / "selections.json"
    command = ["train", "sparsity-search", "select", "--baseline", str(results), "--layers", "14"]
    assert main([*command, "--out", str(selections)]) == 0
    rows = _read(selections)
    assert len(rows) == 20
    assert {row["layer"] for row in rows} == {14}


def test_propose_and_parse_layer14_round(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    grid = tmp_path / "grid.json"
    main(["train", "sparsity-search", "grid", "--protocol", str(PROTOCOL), "--out", str(grid)])
    _write(tmp_path / "summaries.json", _summaries(_read(grid), scale=3.0, only=("rms", "none")))
    results = tmp_path / "results.json"
    main(
        [
            "train",
            "sparsity-search",
            "grid-select",
            "--units",
            str(grid),
            "--summaries",
            str(tmp_path / "summaries.json"),
            "--out",
            str(results),
        ]
    )

    assert main(["train", "sparsity-search", "propose", "--stage", "layer14-round1"]) == 0
    round1 = json.loads(capsys.readouterr().out)
    assert len(round1) == 64
    round1_path = _write(tmp_path / "round1.json", round1)
    round1_summaries = _write(tmp_path / "round1_summaries.json", _summaries(round1, scale=3.0, only=("rms", "none")))
    trials = tmp_path / "trials.json"
    command = ["train", "sparsity-search", "trials", "--units", str(round1_path), "--summaries", str(round1_summaries)]
    assert main([*command, "--out", str(trials)]) == 0
    assert {row["layer"] for row in _read(trials)} == {14}

    command = ["train", "sparsity-search", "propose", "--stage", "layer14-round", "--baseline", str(results)]
    with pytest.raises(SystemExit):
        main([*command, "--trials", str(trials)])
    assert main([*command, "--trials", str(trials), "--round", "2", "--out", str(tmp_path / "round2.json")]) == 0
    round2 = _read(tmp_path / "round2.json")
    assert round2
    assert all("__autotune_r2_" in unit["id"] for unit in round2)

    command = ["train", "sparsity-search", "propose", "--stage", "layer14-target-grid", "--baseline", str(results)]
    assert main([*command, "--trials", str(trials), "--round", "3", "--out", str(tmp_path / "round3.json")]) == 0
    assert all(unit["source"] == "round3" for unit in _read(tmp_path / "round3.json"))


def test_propose_remaining_layer_rounds(tmp_path: Path) -> None:
    grid = tmp_path / "grid.json"
    main(["train", "sparsity-search", "grid", "--protocol", str(PROTOCOL), "--out", str(grid)])
    units = _read(grid)
    summaries = _write(tmp_path / "summaries.json", _summaries(units, scale=2.5))
    results = tmp_path / "results.json"
    command = ["train", "sparsity-search", "grid-select", "--units", str(grid), "--summaries", str(summaries)]
    main([*command, "--out", str(results)])
    reference_rows = [
        {**row, "initial_l0": 100 if row["sae_type"] == "jumprelu" else None, "source": "baseline"}
        for row in _read(results)["candidates"]
        if row["layer"] == 14
    ]
    extra = [
        {
            **row,
            "unit_id": f"{row['unit_id']}__i400",
            "initial_l0": 400,
            "validation_mean_l0": 2 * row["validation_mean_l0"],
        }
        for row in reference_rows
        if row["sae_type"] == "jumprelu"
    ]
    reference = _write(tmp_path / "reference.json", reference_rows + extra)

    initial = tmp_path / "initial.json"
    command = ["train", "sparsity-search", "propose", "--stage", "remaining-initial", "--baseline", str(results)]
    assert main([*command, "--reference", str(reference), "--out", str(initial)]) == 0
    proposed = _read(initial)
    assert proposed
    assert {unit["layer"] for unit in proposed} <= {2, 8, 20, 26}
    assert all(unit["source"] == "remaining_round1" for unit in proposed)

    follow = _write(tmp_path / "follow.json", _summaries(proposed, scale=3.0))
    trials = tmp_path / "trials.json"
    command = ["train", "sparsity-search", "trials", "--units", str(initial), "--summaries", str(follow)]
    main([*command, "--out", str(trials)])
    command = ["train", "sparsity-search", "propose", "--stage", "remaining-target-grid", "--baseline", str(results)]
    assert main([*command, "--trials", str(trials), "--round", "2", "--out", str(tmp_path / "round2.json")]) == 0
    assert all(unit["source"] == "remaining_round2" for unit in _read(tmp_path / "round2.json"))


def test_trials_requires_a_summary_per_unit(tmp_path: Path) -> None:
    units = _write(tmp_path / "units.json", [{"id": "a"}])
    summaries = _write(tmp_path / "summaries.json", {})

    with pytest.raises(SystemExit):
        main(["train", "sparsity-search", "trials", "--units", str(units), "--summaries", str(summaries)])
