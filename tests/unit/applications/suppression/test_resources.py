"""Pinned UnlearnCanvas anchor prompts: verification, overrides, cache and download."""

from __future__ import annotations

import hashlib
import io
import urllib.error
from pathlib import Path

import pytest

from dscope.applications.suppression import resources
from dscope.applications.suppression.prompts import UNLEARNCANVAS_OBJECTS


def _write_root(root: Path) -> dict[str, str]:
    digests = {}
    for name in UNLEARNCANVAS_OBJECTS:
        path = resources.prompt_path(root, name)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = f"A {name}.\n".encode()
        path.write_bytes(payload)
        digests[name] = hashlib.sha256(payload).hexdigest()
    return digests


@pytest.fixture
def synthetic(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """A resource root whose digests replace the pinned table; no override, cache in ``tmp_path``."""
    root = tmp_path / "root"
    monkeypatch.setattr(resources, "PROMPT_SHA256", _write_root(root))
    monkeypatch.delenv(resources.RESOURCE_ROOT_ENV, raising=False)
    monkeypatch.setenv(resources.CACHE_DIR_ENV, str(tmp_path / "cache"))
    return root


def test_urls_and_paths_follow_the_pinned_layout() -> None:
    assert resources.prompt_url("Cats").endswith(
        f"/cywinski/SAeUron/{resources.SAEURON_REVISION}/UnlearnCanvas_resources/"
        "anchor_prompts/finetune_prompts/sd_prompt_Cats.txt"
    )
    assert resources.prompt_path("root", "Cats") == Path("root/anchor_prompts/finetune_prompts/sd_prompt_Cats.txt")
    assert tuple(resources.PROMPT_SHA256) == UNLEARNCANVAS_OBJECTS


def test_cache_root_honours_the_cache_environment(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv(resources.CACHE_DIR_ENV, str(tmp_path))

    assert (
        resources.default_cache_root() == tmp_path / "saeuron" / resources.SAEURON_REVISION / "UnlearnCanvas_resources"
    )


def test_explicit_root_and_environment_override_are_verified(synthetic: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert resources.ensure_unlearncanvas_resources(synthetic) == synthetic
    monkeypatch.setenv(resources.RESOURCE_ROOT_ENV, str(synthetic))
    assert resources.ensure_unlearncanvas_resources() == synthetic

    resources.prompt_path(synthetic, "Cats").write_text("edited\n", encoding="utf-8")
    with pytest.raises(resources.ResourceError, match="sd_prompt_Cats.txt: SHA-256 differs"):
        resources.ensure_unlearncanvas_resources()


def test_missing_cache_downloads_each_file_once(synthetic: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    requested: list[str] = []

    def urlopen(url: str, timeout: float) -> io.BytesIO:
        del timeout
        requested.append(url)
        name = url.rsplit("sd_prompt_", 1)[1].removesuffix(".txt")
        return io.BytesIO(resources.prompt_path(synthetic, name).read_bytes())

    monkeypatch.setattr(resources.urllib.request, "urlopen", urlopen)

    root = resources.ensure_unlearncanvas_resources()
    again = resources.ensure_unlearncanvas_resources()

    assert root == again == resources.default_cache_root()
    assert len(requested) == len(UNLEARNCANVAS_OBJECTS)
    assert resources.prompt_path(root, "Cats").read_bytes() == resources.prompt_path(synthetic, "Cats").read_bytes()


def test_offline_download_fails_with_the_override_hint(synthetic: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    del synthetic

    def offline(url: str, timeout: float) -> io.BytesIO:
        raise urllib.error.URLError("network is unreachable")

    monkeypatch.setattr(resources.urllib.request, "urlopen", offline)

    with pytest.raises(resources.ResourceError, match=resources.RESOURCE_ROOT_ENV):
        resources.ensure_unlearncanvas_resources()
    with pytest.raises(resources.ResourceError, match="not cached"):
        resources.ensure_unlearncanvas_resources(download=False)


def test_a_tampered_download_is_rejected(synthetic: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    del synthetic
    monkeypatch.setattr(resources.urllib.request, "urlopen", lambda url, timeout: io.BytesIO(b"tampered"))

    with pytest.raises(resources.ResourceError, match="expected"):
        resources.ensure_unlearncanvas_resources()
    assert not any(resources.default_cache_root().rglob("*.txt"))


@pytest.mark.network
def test_pinned_files_download_and_verify(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(resources.RESOURCE_ROOT_ENV, raising=False)

    root = resources.ensure_unlearncanvas_resources(cache_root=tmp_path / "cache")

    assert resources.verify_resource_root(root) == root
