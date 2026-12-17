"""The ``python -m paper.render`` runner."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from paper import render

ROOT = Path(__file__).resolve().parents[2]


def test_all_renders_every_item(rendered_dir: Path) -> None:
    written = sorted(path.relative_to(rendered_dir).as_posix() for path in rendered_dir.rglob("*") if path.is_file())
    assert len(written) == 19
    assert sum(name.endswith(".pdf") for name in written) == 9
    assert sum(name.endswith(".tex") for name in written) == 10
    assert all((rendered_dir / name).stat().st_size > 0 for name in written)


def test_each_item_renders_alone(tmp_path: Path) -> None:
    for key in render.REGISTRY:
        paths = render.render([key], tmp_path / key)
        assert paths
        assert all(path.is_file() and path.is_relative_to(tmp_path / key) for path in paths)


def test_rendering_is_deterministic(tmp_path: Path) -> None:
    first = render.render(["fig4", "tab1"], tmp_path / "a")
    second = render.render(["fig4", "tab1"], tmp_path / "b")
    for a, b in zip(first, second, strict=True):
        assert a.read_bytes() == b.read_bytes()


def test_unknown_item_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(KeyError):
        render.render(["fig99"], tmp_path)


def test_command_line(tmp_path: Path) -> None:
    listing = subprocess.run(
        [sys.executable, "-m", "paper.render", "--list"], cwd=ROOT, check=True, capture_output=True, text=True
    ).stdout
    assert [line.split()[0] for line in listing.splitlines()] == list(render.REGISTRY)
    result = subprocess.run(
        [sys.executable, "-m", "paper.render", "tab7", "--out", str(tmp_path)],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    assert result.stdout.strip() == str(tmp_path / "tables" / "tab7_visual_index_size.tex")
    missing = subprocess.run([sys.executable, "-m", "paper.render", "tab7"], cwd=ROOT, capture_output=True, text=True)
    assert missing.returncode == 2
    unknown = subprocess.run(
        [sys.executable, "-m", "paper.render", "fig99", "--out", str(tmp_path)],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert unknown.returncode == 2
    assert "unknown ITEM fig99" in unknown.stderr
