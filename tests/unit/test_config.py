from __future__ import annotations

import pytest

from dscope.config import apply_overrides, load_config, parse_value, save_config


def test_apply_overrides_supports_dotted_values() -> None:
    config = {"train": {"lr": 1e-4}, "runtime": {"synthetic": False}}

    merged = apply_overrides(config, ["--train.lr", "3e-4", "--runtime.synthetic=true"])

    assert merged["train"]["lr"] == 3e-4
    assert merged["runtime"]["synthetic"] is True
    assert config["train"]["lr"] == 1e-4


def test_parse_value_reads_scientific_notation_as_float() -> None:
    assert parse_value("1e-4") == 1e-4
    assert parse_value("3") == 3
    assert parse_value("none") == "none"


def test_override_errors_name_the_key() -> None:
    with pytest.raises(ValueError, match="must start with '--'"):
        apply_overrides({}, ["train.lr", "1"])
    with pytest.raises(ValueError, match="missing value"):
        apply_overrides({}, ["--train.lr"])


def test_save_and_load_config_round_trip(tmp_path) -> None:
    config = {"b": {"x": 1}, "a": [1, 2]}

    save_config(config, tmp_path / "nested" / "config.yaml")

    assert load_config(tmp_path / "nested" / "config.yaml") == config
