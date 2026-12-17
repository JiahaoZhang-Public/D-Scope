from __future__ import annotations

from dscope.runtime import git_commit


def test_git_commit_outside_git_is_unknown(tmp_path) -> None:
    assert git_commit(tmp_path) == "(unknown)"
