from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

from dscope.train.logging import NullWandbRun, init_wandb, require_wandb


def test_disabled_wandb_does_not_import_the_package(monkeypatch, tmp_path) -> None:
    monkeypatch.setitem(sys.modules, "wandb", None)

    assert isinstance(init_wandb({"wandb": {"enabled": False}}, run_dir=tmp_path), NullWandbRun)
    assert isinstance(init_wandb({}, run_dir=tmp_path), NullWandbRun)


def test_enabled_wandb_without_package_names_the_extra(monkeypatch, tmp_path) -> None:
    monkeypatch.setitem(sys.modules, "wandb", None)

    with pytest.raises(ImportError, match=r"d-scope\[wandb\]"):
        init_wandb({"wandb": {"enabled": True}}, run_dir=tmp_path)


def test_require_wandb_is_a_no_op_when_logging_is_disabled(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "wandb", None)

    require_wandb({"wandb": {"enabled": False}})
    require_wandb({})


def test_require_wandb_fails_fast_without_the_package(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "wandb", None)

    with pytest.raises(ImportError, match=r"d-scope\[wandb\]"):
        require_wandb({"wandb": {"enabled": True, "mode": "offline"}})


def test_require_wandb_checks_the_config_without_starting_a_run(monkeypatch) -> None:
    started = []
    monkeypatch.setitem(sys.modules, "wandb", SimpleNamespace(init=lambda **kwargs: started.append(kwargs)))

    require_wandb({"wandb": {"enabled": True, "mode": "offline"}})
    with pytest.raises(ValueError, match="unsupported wandb.mode"):
        require_wandb({"wandb": {"enabled": True, "mode": "cloud"}})
    with pytest.raises(TypeError, match="wandb.settings must be a mapping"):
        require_wandb({"wandb": {"enabled": True, "settings": ["x"]}})
    assert started == []


def test_init_wandb_defaults_to_the_d_scope_project(monkeypatch, tmp_path) -> None:
    started = []
    monkeypatch.setitem(
        sys.modules, "wandb", SimpleNamespace(init=lambda **kwargs: started.append(kwargs) or SimpleNamespace())
    )

    init_wandb({"wandb": {"enabled": True, "mode": "offline"}}, run_dir=tmp_path)
    init_wandb({"wandb": {"enabled": True, "mode": "offline", "project": "other"}}, run_dir=tmp_path)

    assert [kwargs["project"] for kwargs in started] == ["d-scope", "other"]
