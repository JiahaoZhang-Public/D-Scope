"""The example notebooks of ``examples/``: the CPU notebooks run, and every notebook is fit to publish.

- ``quickstart.ipynb``, ``benchmark_results.ipynb`` and ``codebook.ipynb`` run on a CPU in seconds. They are committed
  with their outputs, executed top to bottom, and are executed here headless with nbclient from the
  repository root or ``examples/``. The execution tests carry
  the marker ``notebooks`` and are skipped without the ``notebooks`` extra (nbclient, nbformat,
  ipykernel, matplotlib and pandas).
- ``retrieve_and_steer.ipynb`` needs a GPU and the released artifacts. It is committed without
  outputs and only checked statically.
- Every notebook carries generic metadata (the ``python3`` kernelspec, no execution timings), and its
  sources, text outputs and metadata, committed or freshly executed, contain no absolute paths of the
  machine that ran it, no access tokens and none of a list of excluded terms. Embedded images are
  base64 payloads and are not scanned. The excluded terms and path fragments are stored as code
  points, as in ``tests/test_repository_boundary.py``, so that this file does not contain them.
"""

from __future__ import annotations

import json
import re
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ROOT / "examples"
CPU_NOTEBOOKS = ("quickstart.ipynb", "benchmark_results.ipynb", "codebook.ipynb")
GPU_NOTEBOOKS = ("retrieve_and_steer.ipynb",)
NOTEBOOKS = CPU_NOTEBOOKS + GPU_NOTEBOOKS
KERNELSPEC = {"display_name": "Python 3", "language": "python", "name": "python3"}
NOTEBOOK_METADATA = {"kernelspec": KERNELSPEC, "language_info": {"name": "python"}}
CELL_TIMEOUT_SECONDS = 120
MAX_NOTEBOOK_BYTES = 400_000


def _decode(*codepoints: int) -> str:
    return "".join(chr(codepoint) for codepoint in codepoints)


# Excluded terms, matched case-insensitively as whole words.
EXCLUDED_TERMS = (
    _decode(105, 99, 108, 114),
    _decode(110, 101, 117, 114, 105, 112, 115),
    _decode(105, 99, 109, 108),
    _decode(99, 118, 112, 114),
    _decode(105, 99, 99, 118),
    _decode(101, 99, 99, 118),
    _decode(97, 97, 97, 105),
    _decode(99, 111, 110, 102, 101, 114, 101, 110, 99, 101),
    _decode(115, 117, 98, 109, 105, 115, 115, 105, 111, 110),
    _decode(115, 117, 98, 109, 105, 116, 116, 101, 100),
    _decode(117, 110, 100, 101, 114, 32, 114, 101, 118, 105, 101, 119),
    _decode(100, 111, 117, 98, 108, 101, 45, 98, 108, 105, 110, 100),
    _decode(100, 111, 117, 98, 108, 101, 32, 98, 108, 105, 110, 100),
    _decode(99, 97, 109, 101, 114, 97, 45, 114, 101, 97, 100, 121),
    _decode(99, 97, 109, 101, 114, 97, 32, 114, 101, 97, 100, 121),
    _decode(114, 101, 98, 117, 116, 116, 97, 108),
    _decode(111, 112, 101, 110, 114, 101, 118, 105, 101, 119),
    _decode(97, 114, 120, 105, 118),
    _decode(98, 105, 98, 116, 101, 120),
    _decode(99, 105, 116, 97, 116, 105, 111, 110),
    _decode(99, 105, 116, 101),
)
EXCLUDED = re.compile(r"\b(?:" + "|".join(re.escape(term) for term in EXCLUDED_TERMS) + r")s?\b", re.IGNORECASE)

# Absolute paths of user, system and temporary directories, and installed-package paths.
PATH_FRAGMENTS = (
    _decode(47, 85, 115, 101, 114, 115, 47),
    _decode(47, 104, 111, 109, 101, 47),
    _decode(47, 114, 111, 111, 116, 47),
    _decode(47, 112, 114, 105, 118, 97, 116, 101, 47),
    _decode(47, 118, 97, 114, 47, 102, 111, 108, 100, 101, 114, 115, 47),
    _decode(47, 116, 109, 112, 47),
    _decode(58, 92, 85, 115, 101, 114, 115),
    _decode(115, 105, 116, 101, 45, 112, 97, 99, 107, 97, 103, 101, 115),
    _decode(126, 47),
)
# Hugging Face and GitHub access tokens.
TOKENS = re.compile(r"\b(?:hf_[A-Za-z0-9]{30,}|gh[pousr]_[A-Za-z0-9]{30,})")


def _load(name: str) -> dict[str, Any]:
    loaded = json.loads((EXAMPLES / name).read_text(encoding="utf-8"))
    assert isinstance(loaded, dict)
    return loaded


def _code_cells(notebook: dict[str, Any]) -> list[dict[str, Any]]:
    return [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]


def _has_output(cell: dict[str, Any]) -> bool:
    """Whether a code cell has an output other than warnings on standard error (which vary by platform)."""
    return any(output.get("name") != "stderr" for output in cell["outputs"])


def _text(value: Any) -> str:
    return "".join(value) if isinstance(value, list) else str(value)


def _texts(notebook: dict[str, Any]) -> Iterator[tuple[str, str]]:
    """``(where, text)`` for the metadata, every source and every text output; image payloads are skipped."""
    yield "notebook metadata", json.dumps(notebook.get("metadata", {}))
    for index, cell in enumerate(notebook["cells"]):
        yield f"cell {index} source", _text(cell["source"])
        yield f"cell {index} metadata", json.dumps(cell.get("metadata", {}))
        for output in cell.get("outputs", []):
            where = f"cell {index} output"
            if output["output_type"] == "stream":
                yield where, _text(output["text"])
            elif output["output_type"] == "error":
                yield where, " ".join([output["ename"], output["evalue"], *output["traceback"]])
            for mime, value in output.get("data", {}).items():
                if not mime.startswith("image/"):
                    yield f"{where} {mime}", _text(value)
            yield f"{where} metadata", json.dumps(output.get("metadata", {}))


def _machine_paths() -> list[str]:
    """This checkout, the home and the temporary directory, as written into outputs on this machine."""
    paths = {str(ROOT), str(Path.home()), tempfile.gettempdir(), str(Path(tempfile.gettempdir()).resolve())}
    return sorted(path for path in paths if len(path) > 1)


def _publishing_problems(notebook: dict[str, Any]) -> list[str]:
    problems = []
    for where, text in _texts(notebook):
        found = sorted({match.group(0).lower() for match in EXCLUDED.finditer(text)})
        found += [fragment for fragment in (*PATH_FRAGMENTS, *_machine_paths()) if fragment in text]
        found += ["access token" for _ in TOKENS.finditer(text)]
        if found:
            problems.append(f"{where}: {found}")
    return problems


def test_every_notebook_is_known_and_listed_in_the_examples_readme() -> None:
    assert sorted(path.name for path in EXAMPLES.glob("*.ipynb")) == sorted(NOTEBOOKS)
    readme = (EXAMPLES / "README.md").read_text(encoding="utf-8")
    assert all(f"`{name}`" in readme for name in NOTEBOOKS)


def test_the_exclusion_patterns_match_what_they_should() -> None:
    assert EXCLUDED.search(" ".join(EXCLUDED_TERMS[:3]).upper())
    assert not EXCLUDED.search("recited incitement; excited overview of a submissive")
    assert TOKENS.search("token hf_" + "a" * 34)


@pytest.mark.parametrize("name", NOTEBOOKS)
def test_notebook_is_a_valid_nbformat_4_notebook(name: str) -> None:
    nbformat = pytest.importorskip("nbformat")
    notebook = nbformat.read(EXAMPLES / name, as_version=4)
    nbformat.validate(notebook)
    assert notebook.nbformat == 4


@pytest.mark.parametrize("name", NOTEBOOKS)
def test_notebook_metadata_is_generic(name: str) -> None:
    notebook = _load(name)
    assert notebook["metadata"] == NOTEBOOK_METADATA
    for cell in notebook["cells"]:
        assert set(cell.get("metadata", {})) <= {"tags"}, cell["id"]
        for output in cell.get("outputs", []):
            assert set(output.get("metadata", {})) <= {"needs_background"}, cell["id"]


@pytest.mark.parametrize("name", NOTEBOOKS)
def test_committed_notebook_is_fit_to_publish(name: str) -> None:
    assert (EXAMPLES / name).stat().st_size <= MAX_NOTEBOOK_BYTES
    assert _publishing_problems(_load(name)) == []


@pytest.mark.parametrize("name", GPU_NOTEBOOKS)
def test_gpu_notebook_is_committed_without_outputs(name: str) -> None:
    cells = _code_cells(_load(name))
    assert cells
    assert all(cell["outputs"] == [] and cell["execution_count"] is None for cell in cells)


@pytest.mark.parametrize("name", CPU_NOTEBOOKS)
def test_cpu_notebook_is_committed_executed_top_to_bottom(name: str) -> None:
    cells = _code_cells(_load(name))
    assert [cell["execution_count"] for cell in cells] == list(range(1, len(cells) + 1))
    outputs = [output for cell in cells for output in cell["outputs"]]
    assert outputs
    assert not [output for output in outputs if output["output_type"] == "error"]
    assert not [output for output in outputs if output.get("name") == "stderr"]


@pytest.mark.notebooks
@pytest.mark.parametrize(
    ("name", "cwd"),
    [
        ("quickstart.ipynb", "."),
        ("codebook.ipynb", "examples"),
        ("benchmark_results.ipynb", "."),
        ("benchmark_results.ipynb", "examples"),
    ],
)
def test_cpu_notebook_executes(name: str, cwd: str) -> None:
    """Run every cell in a fresh kernel; a cell that raises (including a notebook's own asserts) fails."""
    nbformat = pytest.importorskip("nbformat")
    nbclient = pytest.importorskip("nbclient")
    for module in ("ipykernel", "matplotlib", "pandas"):
        pytest.importorskip(module)
    notebook = nbformat.read(EXAMPLES / name, as_version=4)
    client = nbclient.NotebookClient(
        notebook,
        timeout=CELL_TIMEOUT_SECONDS,
        kernel_name="python3",
        record_timing=False,
        resources={"metadata": {"path": str(ROOT / cwd)}},
    )
    client.execute()
    executed = json.loads(nbformat.writes(notebook))
    # The committed outputs are current: the same code cells produce output.
    committed = _code_cells(_load(name))
    assert [_has_output(cell) for cell in _code_cells(executed)] == [_has_output(cell) for cell in committed]
    assert _publishing_problems(executed) == []
