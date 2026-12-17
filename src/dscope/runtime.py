"""Runtime helpers for training commands.

Bottom layer: must not import any other ``dscope`` module.
"""

from __future__ import annotations

import subprocess
from pathlib import Path


def git_commit(repo: str | Path = ".") -> str:
    """Return the current git commit or `(unknown)` outside git."""
    try:
        result = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return "(unknown)"
    return result.stdout.strip()
