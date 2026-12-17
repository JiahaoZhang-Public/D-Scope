"""SigLIP 2 image encoder for feature evidence (paper Sec. 3.1).

The frozen visual encoder is ``dscope.evaluate.coherence.TransformersVisualEncoder``
(the semantic-coherence evaluator uses the same wrapper), re-exported here.
``siglip2_encoder_mapping`` is the encoder specification the feature catalog and
index builds use: SigLIP 2 so400m, pooled ``get_image_features`` output,
384-pixel input, bfloat16, PIL processor backend.
"""

from __future__ import annotations

from typing import Any

from dscope.evaluate.coherence import (
    TransformersVisualEncoder,
    VisualEncoder,
    VisualEncoderConfig,
    build_visual_encoder,
)

__all__ = [
    "SIGLIP2_MODEL",
    "TransformersVisualEncoder",
    "VisualEncoder",
    "VisualEncoderConfig",
    "build_visual_encoder",
    "siglip2_encoder_mapping",
]

SIGLIP2_MODEL = "google/siglip2-so400m-patch16-384"


def siglip2_encoder_mapping(*, model_name: str, revision: str, device: str, batch_size: int) -> dict[str, Any]:
    """Return the ``VisualEncoderConfig`` mapping of the catalog and index SigLIP 2 encoder."""
    return {
        "name": "siglip2_so400m",
        "model_name": model_name,
        "revision": revision,
        "pooling": "image_features",
        "input_size": 384,
        "device": device,
        "precision": "bf16",
        "batch_size": batch_size,
        "processor_backend": "pil",
    }
