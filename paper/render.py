"""Render the paper's quantitative figures and tables from ``paper/data/``.

Usage (from the repository root)::

    python -m paper.render all --out build/paper
    python -m paper.render fig3 fig4 tab1 --out build/paper

Figures are written as PDF and tables as ``.tex`` under ``--out``, using the
figure folder layout of the paper sources (for example
``fig3_sae_training/training_recipe.pdf``) and ``tables/`` for tables.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from paper.figures import (
    broader_uses,
    category_context,
    depth_distributions,
    dictionary_quality,
    sparsity_evidence,
    steering,
    style_configurations,
)
from paper.tables import dictionary_results, readout_tables, steering_main, style_tables, visual_index_size


@dataclass(frozen=True)
class Item:
    """One renderable paper item."""

    key: str
    label: str
    render: Callable[[Path], list[Path]]


def _dictionary_table(model: str) -> Callable[[Path], list[Path]]:
    return lambda out_dir: dictionary_results.render(out_dir, (model,))


def _style_table(key: str) -> Callable[[Path], list[Path]]:
    return lambda out_dir: style_tables.render(out_dir, (key,))


def _readout_table(key: str) -> Callable[[Path], list[Path]]:
    return lambda out_dir: readout_tables.render(out_dir, (key,))


ITEMS = (
    Item("fig3", "Figure 3: dictionary quality of the 150 SAEs", dictionary_quality.render),
    Item("fig4", "Figure 4 (b), (c) and legend: steering trade-off and centering", steering.render),
    Item("fig5", "Figure 5: realized sparsity and visual evidence", sparsity_evidence.render),
    Item("fig6", "Figure 6: dictionary quality across layers", depth_distributions.render),
    Item("fig7", "Figure 7: target alignment by concept category and source context", category_context.render),
    Item("fig8", "Figure 8 (a): style suppression of the representative dictionaries", broader_uses.render),
    Item("fig9", "Figure 9: style-suppression trade-offs across dictionaries", style_configurations.render),
    Item("fig13", "Figure 13 (b): pooling-sensitivity table of the nudity readout", _readout_table("fig13")),
    Item("tab1", "Table 1: complete fine-grained steering benchmark", steering_main.render),
    Item("tab4", "Table 4: complete SAE results for SANA-Sprint", _dictionary_table("sana")),
    Item("tab5", "Table 5: complete SAE results for Nitro-1-PixArt", _dictionary_table("nitro")),
    Item("tab7", "Table 7: visual index size", visual_index_size.render),
    Item("tab10", "Table 10: style-evaluator accuracy", _style_table("tab10")),
    Item("tab11", "Table 11: recognition accuracy of the retained styles", _style_table("tab11")),
    Item("tab13", "Table 13: complete style-suppression results", _style_table("tab13")),
    Item("tab14", "Table 14: per-style results of the representative dictionaries", _style_table("tab14")),
    Item("tab15", "Table 15: readout dataset composition and annotation counts", _readout_table("tab15")),
)
REGISTRY = {item.key: item for item in ITEMS}


def render(keys: Sequence[str], out_dir: Path) -> list[Path]:
    """Render the given items (or ``all``) into ``out_dir``; return the written files."""
    selected = list(REGISTRY) if "all" in keys else list(dict.fromkeys(keys))
    unknown = [key for key in selected if key not in REGISTRY]
    if unknown:
        raise KeyError(f"unknown paper items: {', '.join(unknown)}")
    written: list[Path] = []
    for key in selected:
        written.extend(REGISTRY[key].render(out_dir))
    return written


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(
        prog="python -m paper.render",
        description="Render the paper's quantitative figures and tables from paper/data/.",
    )
    # Items are validated below rather than with ``choices``: argparse rejects an
    # empty ``nargs="*"`` list against ``choices`` on Python 3.10 and 3.11.
    parser.add_argument("items", nargs="*", metavar="ITEM", help=f"{', '.join(REGISTRY)} or all")
    parser.add_argument("--out", type=Path, help="output directory")
    parser.add_argument("--list", action="store_true", help="print what each item renders and exit")
    args = parser.parse_args(argv)
    if args.list:
        for item in ITEMS:
            print(f"{item.key:6s} {item.label}")
        return 0
    if not args.items or args.out is None:
        parser.error("give at least one ITEM (or all) and --out DIR")
    unknown = sorted(set(args.items) - {*REGISTRY, "all"})
    if unknown:
        parser.error(f"unknown ITEM {', '.join(unknown)}; choose from {', '.join(REGISTRY)} or all")
    for path in render(args.items, args.out):
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
