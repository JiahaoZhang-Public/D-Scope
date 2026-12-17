"""Shared helpers for ``dscope`` subcommand groups."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from typing import Any

from dscope.config import apply_overrides, load_config

Handler = Callable[[argparse.Namespace, list[str]], int]


def add_group(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
    name: str,
    *,
    help_text: str,
) -> argparse._SubParsersAction[argparse.ArgumentParser]:
    """Add a subcommand group whose bare invocation prints the group help."""
    group = subparsers.add_parser(name, help=help_text, description=help_text)
    group.set_defaults(handler=_print_help(group))
    return group.add_subparsers(title="commands", metavar="<command>")


def add_command(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
    name: str,
    *,
    help_text: str,
    handler: Handler,
) -> argparse.ArgumentParser:
    """Add one command to a group and bind its handler."""
    parser = subparsers.add_parser(name, help=help_text, description=help_text)
    parser.set_defaults(handler=handler)
    return parser


def resolve_device(value: str) -> str:
    """Resolve a ``--device`` value: ``auto`` is ``cuda`` when a CUDA device is visible, else ``cpu``."""
    if value != "auto":
        return value
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def load_config_with_overrides(path: str, overrides: Sequence[str]) -> dict[str, Any]:
    """Load a YAML config and apply dotted ``--key value`` overrides."""
    return apply_overrides(load_config(path), list(overrides))


def _print_help(parser: argparse.ArgumentParser) -> Handler:
    def handler(_args: argparse.Namespace, extras: list[str]) -> int:
        if extras:
            parser.error(f"unrecognized arguments: {' '.join(extras)}")
        parser.print_help()
        return 0

    return handler


def add_strict_command(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
    name: str,
    *,
    help_text: str,
    handler: Callable[[argparse.Namespace], int],
) -> argparse.ArgumentParser:
    """Add a command that takes no dotted config overrides: unrecognized arguments are an error."""
    parser = subparsers.add_parser(name, help=help_text, description=help_text)

    def strict_handler(args: argparse.Namespace, extras: list[str]) -> int:
        if extras:
            parser.error(f"unrecognized arguments: {' '.join(extras)}")
        return handler(args)

    parser.set_defaults(handler=strict_handler)
    return parser
