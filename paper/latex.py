"""Number formatting and ``.tex`` output shared by the table renderers."""

from __future__ import annotations

import re
from pathlib import Path

INPUT_LABELS = {
    "none": "None",
    "mean_center_mean": "Mean center",
    "mean_center_geometric_median": "Geo. center",
    "layernorm_sqrt_d": "LayerNorm",
    "rms": "RMS",
}


def fixed(value: float, digits: int) -> str:
    """``value`` with ``digits`` decimals."""
    return f"{value:.{digits}f}"


def percent(fraction: float, digits: int = 1) -> str:
    """A fraction shown as a percentage with ``digits`` decimals."""
    return f"{100.0 * fraction:.{digits}f}"


def thousands(count: int) -> str:
    """An integer with thousands separators (``15,754``)."""
    return f"{count:,}"


def row(cells: list[str]) -> str:
    """One tabular row."""
    return " & ".join(cells) + r" \\"


def write_tex(path: Path, text: str) -> Path:
    """Write ``text`` (with a trailing newline) to ``path``, creating parent directories."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.rstrip("\n") + "\n", encoding="utf-8")
    return path


_COMMENT = re.compile(r"(?<!\\)%.*")


def canonical(tex: str) -> str:
    """``tex`` without comments and whitespace, for comparing two renderings of one table."""
    return re.sub(r"\s+", "", "\n".join(_COMMENT.sub("", line) for line in tex.splitlines()))
