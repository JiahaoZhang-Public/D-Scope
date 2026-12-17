"""SigLIP 2 text encoder for text-to-feature retrieval (paper Sec. 3.2).

``SiglipTextEncoder`` loads a revision-locked Hugging Face model lazily on the
first call and returns the pooled ``get_text_features`` output for one text as
a float32 CPU vector. The output is **not** L2-normalised; direct queries are
normalised during matching (``dscope.retrieval.match``), and contrastive
queries subtract these raw outputs (``dscope.retrieval.query``).
"""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

__all__ = ["SiglipTextEncoder", "extract_text_embedding"]


class SiglipTextEncoder:
    """Lazy revision-locked SigLIP text encoder for visual-centroid retrieval."""

    def __init__(
        self,
        *,
        model_id: str,
        revision: str,
        device: str = "cpu",
        cache_dir: str | None = None,
        local_files_only: bool = False,
    ) -> None:
        self.model_id = model_id
        self.revision = revision
        self.device = torch.device(device)
        self.cache_dir = cache_dir
        self.local_files_only = local_files_only
        self._model: Any | None = None
        self._processor: Any | None = None

    def _load(self) -> None:
        if self._model is not None:
            return
        from transformers import AutoModel, AutoProcessor

        kwargs: dict[str, Any] = {
            "revision": self.revision,
            "cache_dir": self.cache_dir,
            "local_files_only": self.local_files_only,
        }
        self._processor = AutoProcessor.from_pretrained(self.model_id, **kwargs)  # type: ignore[no-untyped-call]
        model: Any = AutoModel.from_pretrained(self.model_id, **kwargs)
        self._model = model.to(self.device)
        # ``train(False)`` puts the module in inference mode (identical to the ``eval`` method).
        self._model.train(False)

    @torch.inference_mode()
    def __call__(self, text: str) -> Tensor:
        """Return the unnormalised pooled text embedding of ``text`` as a float32 CPU vector."""
        self._load()
        assert self._processor is not None
        assert self._model is not None
        inputs = self._processor(text=[text], padding="max_length", return_tensors="pt").to(self.device)
        result = self._model.get_text_features(**inputs)
        embedding = extract_text_embedding(result)
        return embedding[0].detach().float().cpu()


def extract_text_embedding(result: Any) -> Tensor:
    """Extract one pooled text matrix across Transformers return styles."""
    if isinstance(result, Tensor):
        return result
    for attribute in ("text_embeds", "pooler_output", "last_hidden_state"):
        value = getattr(result, attribute, None)
        if isinstance(value, Tensor):
            return value.mean(dim=1) if attribute == "last_hidden_state" else value
    if isinstance(result, tuple | list):
        for value in result:
            if isinstance(value, Tensor) and value.ndim == 2:
                return value
    raise TypeError(f"could not extract SigLIP text embedding from {type(result).__name__}")
