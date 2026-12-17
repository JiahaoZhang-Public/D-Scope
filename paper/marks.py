"""Plotted values of a figure in data coordinates.

Every figure module exposes ``marks()``: one :class:`Mark` per marker, bar or
summary segment it draws, labelled by panel and series. The test suite
compares these values with the ones extracted from the paper's figure PDFs
(``tests/paper/fixtures/reference/*_marks.csv``).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Mark:
    """A point ``(x, y)`` or a segment ``(x, y)``-``(x2, y2)`` of one panel and series."""

    panel: str
    series: str
    x: float
    y: float
    x2: float | None = None
    y2: float | None = None
