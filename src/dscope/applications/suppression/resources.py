"""UnlearnCanvas anchor prompts from SAeUron at a pinned revision, downloaded on demand.

Style suppression and the style classifier read the official UnlearnCanvas
anchor prompts, one file per object, as distributed in the SAeUron repository
(``UnlearnCanvas_resources/anchor_prompts/finetune_prompts/sd_prompt_<Object>.txt``).
The files are not shipped with ``dscope``: :func:`ensure_unlearncanvas_resources`
returns a *resource root* (the ``UnlearnCanvas_resources`` directory) that holds
them, in this order of preference:

1. an explicit ``root`` argument (``--resource-root`` on the command line);
2. the directory named by ``$DSCOPE_UNLEARNCANVAS_RESOURCES``, for example the
   ``UnlearnCanvas_resources`` folder of a local SAeUron checkout;
3. the user cache (``$DSCOPE_CACHE_DIR``, else ``$XDG_CACHE_HOME/dscope``, else
   ``~/.cache/dscope``), downloading any missing file from the pinned revision.

Every file is checked against the SHA-256 in :data:`PROMPT_SHA256` before use,
so a stale or edited copy is rejected rather than silently used.
"""

from __future__ import annotations

import hashlib
import os
import tempfile
import urllib.error
import urllib.request
from collections.abc import Iterable, Mapping
from pathlib import Path

from dscope.applications.suppression.prompts import UNLEARNCANVAS_OBJECTS
from dscope.hub.digest import sha256_file

__all__ = [
    "CACHE_DIR_ENV",
    "PROMPT_SHA256",
    "PROMPT_SUBDIR",
    "RESOURCE_ROOT_ENV",
    "SAEURON_LICENSE",
    "SAEURON_REPOSITORY",
    "SAEURON_REVISION",
    "ResourceError",
    "default_cache_root",
    "ensure_unlearncanvas_resources",
    "prompt_path",
    "prompt_url",
    "verify_resource_root",
]

SAEURON_REPOSITORY = "cywinski/SAeUron"
SAEURON_REVISION = "1a4302aa47f436fd2df68ece1d763248b83ece37"
SAEURON_LICENSE = "Apache-2.0"
RESOURCE_DIRNAME = "UnlearnCanvas_resources"
PROMPT_SUBDIR = "anchor_prompts/finetune_prompts"
RESOURCE_ROOT_ENV = "DSCOPE_UNLEARNCANVAS_RESOURCES"
CACHE_DIR_ENV = "DSCOPE_CACHE_DIR"
_RAW_BASE = f"https://raw.githubusercontent.com/{SAEURON_REPOSITORY}/{SAEURON_REVISION}/{RESOURCE_DIRNAME}"
_DOWNLOAD_TIMEOUT_SECONDS = 30.0

# SHA-256 of each anchor-prompt file at SAEURON_REVISION.
PROMPT_SHA256: Mapping[str, str] = {
    "Architectures": "071f0b8c62b89d211c108bfbe7fa4f47babbb1954f9a2a2b68563704789ac1a1",
    "Bears": "aa3c490fabcc2a57afc6bfb8dacbbdf386f7df1b5c8572d7c9f86497b486dc7e",
    "Birds": "6ce2400c0c41f81a330dc3fab6277bbcbeec6f085416cbc38e8063dedd55c3f6",
    "Butterfly": "7462d8d3f6323e57d5e8cfa5a2fc4228a091e3fe71fc9772ffe60495fe933fd6",
    "Cats": "989418591e26b55fce18d250366baf40138a92b5c34500420f74c8e8c1f871ce",
    "Dogs": "ae4633e29bf4de5897524dfb101d6f4678faf70d846730f4cdfd9733ce02ea1f",
    "Fishes": "058d97901979d5436b8fd7654a51793a33cea5a163489723ea973cb6b2277fd7",
    "Flame": "2edc440a11e4c65e96a8a6bf901a71ebc77d97176286bd505b21b28e686e4d61",
    "Flowers": "c28d2b7dde91c258f6b867386ef3ac6f9a2279b31164a8b4b6111d362fe03f2b",
    "Frogs": "8994dce54be66fc47ca0f35cb43b9610d9d87352300cf0ab9e28ef70977385b7",
    "Horses": "6a1d5f8d45a3b911b9ee5001a651589ab2e8770128852c262594ce1eb2879317",
    "Human": "626515a45087d1d89c3af7692c3f2a0dc5bb980739e8effb4119fd2fb7b74726",
    "Jellyfish": "bce827750f297c5c61b62fed09ad4f6f926e272ce4e168a0e9aacbfab1424549",
    "Rabbits": "63c8f547b795ef8580aa6d38a6992e4082250baa2d2cb56b533f29e3185d04d4",
    "Sandwiches": "266054dfe44eef54d2272978f7a4e9b7a0207d526156ac850ccba5e172fe567a",
    "Sea": "555fdb4071e84494b66a992dba57dc806189bae0b1535ab076e7f2688db8d765",
    "Statues": "d12c0606ee6ec7064bd5c793faa29719eae9fabd909521af876eb326395134c8",
    "Towers": "91c695470ff19ace5ce933afcb41d4d7df21c0e81c10ee5f2b770fc3dbf761e5",
    "Trees": "de51287ea83311e50124e07b1cfdbd7e34397740e2328b31f67ad86706671dde",
    "Waterfalls": "69d2b608d83b5e326149090f4ae731dbcc21b7ee9d99f9ce064b4881cd7e9f75",
}

if tuple(PROMPT_SHA256) != UNLEARNCANVAS_OBJECTS:  # pragma: no cover - import-time consistency check
    raise AssertionError("PROMPT_SHA256 must list the UnlearnCanvas objects in order")


class ResourceError(RuntimeError):
    """The UnlearnCanvas prompt files are missing, cannot be downloaded, or do not match the pinned revision."""


def prompt_path(resource_root: str | Path, object_name: str) -> Path:
    """Path of one object's anchor-prompt file under a resource root."""
    return Path(resource_root) / PROMPT_SUBDIR / f"sd_prompt_{object_name}.txt"


def prompt_url(object_name: str) -> str:
    """Raw download URL of one object's anchor-prompt file at the pinned revision."""
    return f"{_RAW_BASE}/{PROMPT_SUBDIR}/sd_prompt_{object_name}.txt"


def default_cache_root() -> Path:
    """Resource root inside the user cache for the pinned revision."""
    configured = os.environ.get(CACHE_DIR_ENV, "").strip()
    if configured:
        base = Path(configured).expanduser()
    else:
        xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
        base = (Path(xdg).expanduser() if xdg else Path.home() / ".cache") / "dscope"
    return base / "saeuron" / SAEURON_REVISION / RESOURCE_DIRNAME


def _mismatches(resource_root: Path, objects: Iterable[str]) -> list[str]:
    problems = []
    for object_name in objects:
        path = prompt_path(resource_root, object_name)
        if not path.is_file():
            problems.append(f"{path.name}: missing")
        elif sha256_file(path) != PROMPT_SHA256[object_name]:
            problems.append(f"{path.name}: SHA-256 differs from {SAEURON_REPOSITORY}@{SAEURON_REVISION[:12]}")
    return problems


def verify_resource_root(resource_root: str | Path, objects: Iterable[str] = UNLEARNCANVAS_OBJECTS) -> Path:
    """Return ``resource_root`` after checking every requested prompt file against :data:`PROMPT_SHA256`."""
    root = Path(resource_root).expanduser()
    problems = _mismatches(root, objects)
    if problems:
        raise ResourceError(f"UnlearnCanvas resources at {root} are not the pinned files: " + "; ".join(problems))
    return root


def _download(object_name: str, destination: Path) -> None:
    url = prompt_url(object_name)
    try:
        with urllib.request.urlopen(url, timeout=_DOWNLOAD_TIMEOUT_SECONDS) as response:
            payload = response.read()
    except (urllib.error.URLError, OSError) as error:
        raise ResourceError(
            f"could not download {url} ({error}). Without network access, point --resource-root or "
            f"${RESOURCE_ROOT_ENV} at the {RESOURCE_DIRNAME} directory of a SAeUron checkout at revision "
            f"{SAEURON_REVISION}."
        ) from error
    digest = hashlib.sha256(payload).hexdigest()
    if digest != PROMPT_SHA256[object_name]:
        raise ResourceError(f"downloaded {url} has SHA-256 {digest}, expected {PROMPT_SHA256[object_name]}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False, suffix=".part") as handle:
        handle.write(payload)
        partial = Path(handle.name)
    partial.replace(destination)


def ensure_unlearncanvas_resources(
    root: str | Path | None = None,
    *,
    download: bool = True,
    cache_root: str | Path | None = None,
) -> Path:
    """Return a verified UnlearnCanvas resource root (see the module docstring for the lookup order).

    With ``root`` or ``$DSCOPE_UNLEARNCANVAS_RESOURCES`` set, the files there are
    verified and nothing is downloaded. Otherwise missing or mismatching files
    in the cache (``cache_root`` when given) are fetched from the pinned
    revision, unless ``download`` is false. Raises :class:`ResourceError`.
    """
    explicit = root if root is not None else (os.environ.get(RESOURCE_ROOT_ENV, "").strip() or None)
    if explicit is not None:
        return verify_resource_root(explicit)
    cached = Path(cache_root).expanduser() if cache_root is not None else default_cache_root()
    missing = [name for name in UNLEARNCANVAS_OBJECTS if _mismatches(cached, [name])]
    if missing and not download:
        raise ResourceError(
            f"UnlearnCanvas prompts are not cached at {cached} (missing or stale: {', '.join(missing)}); "
            f"allow the download or set ${RESOURCE_ROOT_ENV}"
        )
    for object_name in missing:
        _download(object_name, prompt_path(cached, object_name))
    return verify_resource_root(cached)
