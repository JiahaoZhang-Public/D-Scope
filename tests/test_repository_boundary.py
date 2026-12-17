"""Published files must not leak internal infrastructure, publication status or depend on the legacy packages.

The scan covers the package, configs, docs, examples (the notebooks without
their embedded images), benchmark data, paper scripts and the tests, including
every text file of the golden fixtures. Only the explicit oracle tests
(``ORACLE_TESTS``) may import the legacy packages, which they use to compare
against the legacy implementation directly.

The forbidden fragments are stored as code points so that this file does not
itself contain them.
"""

from __future__ import annotations

import ast
import json
import re
import subprocess
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
SCANNED_DIRS = ("src", "configs", "docs", "examples", "benchmarks", "paper", "tests", "scripts")
SCANNED_FILES = ("CITATION.cff", "README.md", "CHANGELOG.md", "pyproject.toml", "environment.yml")
TEXT_SUFFIXES = {
    ".cfg",
    ".cff",
    ".csv",
    ".ini",
    ".ipynb",
    ".json",
    ".jsonl",
    ".md",
    ".py",
    ".sh",
    ".tex",
    ".toml",
    ".tsv",
    ".txt",
    ".yaml",
    ".yml",
}


def _decode(*codepoints: int) -> str:
    return "".join(chr(codepoint) for codepoint in codepoints)


_OPS = _decode(111, 112, 115)

# Personal and cluster paths, compute providers and hosts, schedulers, tracking URLs.
INFRASTRUCTURE_TERMS = (
    _decode(47, 117, 115, 101, 114, 115, 47),
    _decode(47, 104, 111, 109, 101, 47),
    _decode(47, 118, 97, 115, 116, 47),
    _decode(47, 114, 111, 111, 116, 47),
    _decode(47, 119, 111, 114, 107, 115, 112, 97, 99, 101, 47),
    _decode(103, 112, 117, 104, 117, 98),
    _decode(97, 117, 116, 111, 100, 108),
    _decode(99, 97, 109, 100),
    _decode(99, 105, 97, 105),
    _decode(109, 98, 122, 117, 97, 105),
    _decode(109, 98, 122, 117, 46, 97, 101),
    _decode(114, 117, 110, 112, 111, 100),
    _decode(108, 111, 103, 105, 110, 45, 115, 116, 117, 100, 101, 110, 116, 45, 108, 97, 98),
    _decode(104, 112, 99, 45, 115, 116, 117, 100, 101, 110, 116),
    _decode(115, 108, 117, 114, 109),
    _decode(115, 98, 97, 116, 99, 104),
    _decode(115, 113, 117, 101, 117, 101),
    _decode(119, 97, 110, 100, 98, 46, 97, 105, 47),
)

# The local execution repository, under its current and planned names.
EXECUTION_REPOSITORY_TERMS = (
    "sae-diffusion-" + _OPS,
    "d-scope-" + _OPS,
    "dscope-" + _OPS,
    "operations " + "workspace",
    _OPS + " repository",
)

# Allow the accepted venue only in the paper heading. Reject review details and unrelated citations.
PUBLICATION_TERMS = (
    _decode(105, 99, 108, 114),
    _decode(115, 117, 98, 109, 105, 115, 115, 105, 111, 110),
    _decode(115, 117, 98, 109, 105, 116, 116, 101, 100),
    _decode(117, 110, 100, 101, 114, 32, 114, 101, 118, 105, 101, 119),
    _decode(100, 111, 117, 98, 108, 101, 45, 98, 108, 105, 110, 100),
    _decode(111, 112, 101, 110, 114, 101, 118, 105, 101, 119),
    _decode(99, 97, 109, 101, 114, 97, 45, 114, 101, 97, 100, 121),
    _decode(114, 101, 98, 117, 116, 116, 97, 108),
    _decode(98, 105, 98, 116, 101, 120),
    _decode(64, 105, 110, 112, 114, 111, 99, 101, 101, 100, 105, 110, 103, 115),
    _decode(64, 109, 105, 115, 99, 123),
    _decode(97, 114, 120, 105, 118),
)

LEGACY_PACKAGES = ("sae_diffusion", "sae_diffusion_experiments")
# Tests that load the legacy implementation as a comparison oracle; no other file may import it.
ORACLE_TESTS = frozenset({"tests/repro/test_checkpoint_compat.py"})
ALLOWED_REMOTES = {"D-Scope"}


def _candidate_paths() -> list[Path]:
    """Files git would track (committed or new and not ignored); falls back to a directory walk."""
    try:
        command = ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard", "--"]
        listed = subprocess.run(
            [*command, *SCANNED_DIRS, *SCANNED_FILES],
            cwd=ROOT,
            check=True,
            capture_output=True,
        ).stdout.decode("utf-8")
        paths = [ROOT / name for name in listed.split("\0") if name]
    except (OSError, subprocess.CalledProcessError):
        paths = [ROOT / name for name in SCANNED_FILES]
        for directory in SCANNED_DIRS:
            paths.extend(path for path in (ROOT / directory).rglob("*") if "__pycache__" not in path.parts)
    return sorted({path for path in paths if path.is_file()})


def _text_files() -> list[Path]:
    paths = [path for path in _candidate_paths() if path.suffix in TEXT_SUFFIXES]
    assert paths, "boundary scan found no files; check SCANNED_DIRS"
    return paths


def _read_text(path: Path) -> str:
    """The text of ``path``; a notebook without the base64 image payloads of its outputs, which are not text."""
    content = path.read_text(encoding="utf-8")
    if path.suffix != ".ipynb":
        return content
    notebook = json.loads(content)
    for cell in notebook.get("cells", []):
        for output in cell.get("outputs", []):
            data = output.get("data", {})
            for mime in [mime for mime in data if mime.startswith("image/") and not mime.startswith("image/svg")]:
                del data[mime]
    return json.dumps(notebook, ensure_ascii=False)


def test_no_internal_infrastructure() -> None:
    offenders = {}
    for path in _text_files():
        content = _read_text(path).lower()
        found = [term for term in INFRASTRUCTURE_TERMS if term in content]
        if found:
            offenders[str(path.relative_to(ROOT))] = found
    assert not offenders


def test_no_reference_to_execution_repository() -> None:
    offenders = [
        str(path.relative_to(ROOT))
        for path in _text_files()
        if any(term in _read_text(path).lower() for term in EXECUTION_REPOSITORY_TERMS)
    ]
    assert not offenders


def test_only_the_public_paper_is_linked_without_review_status() -> None:
    citation = yaml.safe_load((ROOT / "CITATION.cff").read_text())["preferred-citation"]
    assert citation["type"] == "conference-paper"
    assert citation["conference"]["name"] == "International Conference on Learning Representations"
    assert citation["year"] == 2027
    url = f"https://{PUBLICATION_TERMS[-1]}.org/abs/2609.39625"
    assert citation["url"] == url
    venue = f"**{PUBLICATION_TERMS[0]} 2027**"
    offenders = {}
    for path in _text_files():
        content = _read_text(path).lower()
        if path == ROOT / "README.md":
            paper = f"[paper]({url})"
            assert content.count(paper) == 1
            assert content.splitlines().count(venue) == 1
            content = content.replace(paper, "", 1).replace(venue, "", 1)
        if path == ROOT / "CITATION.cff":
            content = content.replace(f"url: {url}", "", 1)
        found = [term for term in PUBLICATION_TERMS if term in content]
        if found:
            offenders[str(path.relative_to(ROOT))] = found
    assert not offenders


def test_links_only_to_this_repository() -> None:
    pattern = re.compile(r"https://github\.com/JiahaoZhang-Public/([A-Za-z0-9_.-]+)")
    for path in _text_files():
        remotes = {name.removesuffix(".git") for name in pattern.findall(_read_text(path))}
        assert remotes <= ALLOWED_REMOTES, (str(path.relative_to(ROOT)), remotes)


_IMPORT_CALLS = {"import_module", "__import__", "importorskip"}


def _imported_modules(tree: ast.AST) -> set[str]:
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            modules.add(node.module)
        elif (
            isinstance(node, ast.Call)
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
            and (
                (isinstance(node.func, ast.Attribute) and node.func.attr in _IMPORT_CALLS)
                or (isinstance(node.func, ast.Name) and node.func.id in _IMPORT_CALLS)
            )
        ):
            modules.add(node.args[0].value)
    return modules


def _legacy_imports(paths: list[Path]) -> dict[str, list[str]]:
    """Legacy modules imported by each of ``paths`` (statements, ``import_module``, ``importorskip``)."""
    found = {}
    for path in paths:
        imported = _imported_modules(ast.parse(path.read_text(encoding="utf-8"), filename=str(path)))
        legacy = sorted(name for name in imported if name.split(".")[0] in LEGACY_PACKAGES)
        if legacy:
            found[path.relative_to(ROOT).as_posix()] = legacy
    return found


def test_package_does_not_import_legacy_packages() -> None:
    sources = sorted((ROOT / "src" / "dscope").rglob("*.py"))
    assert sources
    assert not _legacy_imports(sources)


def test_only_the_oracle_tests_import_legacy_packages() -> None:
    sources = sorted(path for path in (ROOT / "tests").rglob("*.py") if "__pycache__" not in path.parts)
    assert sources
    importing = _legacy_imports(sources)
    assert set(importing) - ORACLE_TESTS == set()
    assert set(importing) == ORACLE_TESTS, "an oracle test no longer imports the legacy packages; update ORACLE_TESTS"
