"""SAE checkpoint save/load."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import torch

from dscope.sae.factory import SAEModel, build_sae_from_config, load_sae_config
from dscope.sae.normalize import ActivationNormalizer


@dataclass(frozen=True)
class CheckpointBundle:
    """Loaded SAE checkpoint components."""

    sae: SAEModel
    normalizer: ActivationNormalizer
    metadata: dict[str, Any]
    optimizer_state: dict[str, Any] | None
    trainer_state: dict[str, Any]


@dataclass(frozen=True)
class HFCheckpointRef:
    """A checkpoint stored as one file in a Hugging Face Hub repository."""

    repo_id: str
    filename: str
    revision: str | None = None
    repo_type: str | None = None


def is_hf_checkpoint_uri(path: str | Path) -> bool:
    """Return whether `path` uses the `hf://` checkpoint URI scheme."""
    return isinstance(path, str) and path.startswith("hf://")


def parse_hf_checkpoint_uri(uri: str) -> HFCheckpointRef:
    """Parse `hf://owner/repo/path/to/sae_checkpoint.pt`.

    A revision can be specified as `hf://owner/repo@revision/path.pt`. The
    repository type can be specified with a leading namespace segment, for
    example `hf://model/owner/repo/path.pt` or `hf://dataset/owner/repo/path.pt`.
    When omitted, Hugging Face Hub's default model repository type is used.
    """
    parsed = urlparse(uri)
    if parsed.scheme != "hf":
        raise ValueError(f"expected hf:// URI, got: {uri}")
    parts = [part for part in (parsed.netloc, *parsed.path.split("/")) if part]
    repo_type: str | None = None
    if parts and parts[0] in {"model", "dataset", "space"}:
        repo_type = parts.pop(0)
    if len(parts) < 3:
        raise ValueError(
            "HF checkpoint URI must include owner, repo, and filename: hf://owner/repo/path/to/sae_checkpoint.pt"
        )
    owner = parts[0]
    repo_name = parts[1]
    revision: str | None = None
    if "@" in repo_name:
        repo_name, revision = repo_name.split("@", 1)
    if not repo_name:
        raise ValueError(f"missing repository name in HF checkpoint URI: {uri}")
    filename = "/".join(parts[2:])
    if not filename:
        raise ValueError(f"missing checkpoint filename in HF checkpoint URI: {uri}")
    return HFCheckpointRef(
        repo_id=f"{owner}/{repo_name}",
        filename=filename,
        revision=revision,
        repo_type=repo_type,
    )


def resolve_checkpoint_path(path: str | Path) -> Path:
    """Resolve a local, run-directory, or `hf://` checkpoint reference."""
    if is_hf_checkpoint_uri(path):
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as exc:
            raise ImportError(
                "Loading hf:// SAE checkpoints requires huggingface-hub. "
                "Install the project dependencies or `pip install huggingface-hub`."
            ) from exc

        ref = parse_hf_checkpoint_uri(str(path))
        return Path(
            hf_hub_download(
                repo_id=ref.repo_id,
                filename=ref.filename,
                revision=ref.revision,
                repo_type=ref.repo_type,
            )
        )

    checkpoint_path = Path(path)
    if checkpoint_path.suffix == ".pt":
        return checkpoint_path
    return checkpoint_path / "checkpoints" / "sae_checkpoint.pt"


def save_checkpoint(
    path: str | Path,
    *,
    sae: SAEModel,
    normalizer: ActivationNormalizer,
    metadata: dict[str, Any],
    trainer_state: dict[str, Any],
    optimizer: torch.optim.Optimizer | None = None,
) -> None:
    """Save SAE weights, normalization, metadata, and optional optimizer state."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "format_version": 2,
        "sae_config": sae.config.as_dict(),
        "sae_state_dict": sae.state_dict(),
        "normalizer": normalizer.state_dict(),
        "metadata": metadata,
        "trainer_state": trainer_state,
        "optimizer_state": None if optimizer is None else optimizer.state_dict(),
    }
    torch.save(checkpoint, path)


def load_checkpoint(path: str | Path, *, map_location: str | torch.device = "cpu") -> CheckpointBundle:
    """Load an SAE checkpoint."""
    checkpoint = torch.load(resolve_checkpoint_path(path), map_location=map_location)
    config = load_sae_config(checkpoint["sae_config"])
    sae = build_sae_from_config(config)
    sae.load_state_dict(checkpoint["sae_state_dict"])
    normalizer = ActivationNormalizer.from_state_dict(checkpoint["normalizer"])
    return CheckpointBundle(
        sae=sae,
        normalizer=normalizer,
        metadata=dict(checkpoint["metadata"]),
        optimizer_state=checkpoint.get("optimizer_state"),
        trainer_state=dict(checkpoint.get("trainer_state", {})),
    )
