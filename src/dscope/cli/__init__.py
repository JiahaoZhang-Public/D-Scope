"""The ``dscope`` command line.

Top layer: may import every other ``dscope`` layer. Each subcommand group is a
module in this package that defines ``register(subparsers)``; add a group by
appending its module name to ``COMMAND_GROUPS``. A command stores its handler
with ``parser.set_defaults(handler=...)``; the handler receives the parsed
namespace and the unparsed arguments (dotted config overrides) and returns the
exit code.
"""

from __future__ import annotations

import argparse
import importlib
from collections.abc import Sequence

from dscope import __version__

__all__ = ["COMMAND_GROUPS", "main"]

COMMAND_GROUPS: tuple[str, ...] = (
    "dscope.cli.data",
    "dscope.cli.train",
    "dscope.cli.evaluate",
    "dscope.cli.evidence",
    "dscope.cli.index",
    "dscope.cli.codebook",
    "dscope.cli.retrieve",
    "dscope.cli.steer",
    "dscope.cli.bench",
    "dscope.cli.suppress",
    "dscope.cli.readout",
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dscope",
        description="D-Scope: decomposing and steering diffusion transformers with sparse autoencoders.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    subparsers = parser.add_subparsers(title="commands", metavar="<command>")
    for module_name in COMMAND_GROUPS:
        importlib.import_module(module_name).register(subparsers)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the ``dscope`` command; with no command, print help and return 0."""
    parser = _build_parser()
    args, extras = parser.parse_known_args(argv)
    handler = getattr(args, "handler", None)
    if handler is None:
        if extras:
            parser.error(f"unrecognized arguments: {' '.join(extras)}")
        parser.print_help()
        return 0
    return int(handler(args, extras))
