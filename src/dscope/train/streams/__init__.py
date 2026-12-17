"""Activation streams that feed the SAE trainer.

Part of ``dscope.train``; follows the same import rules. The config-driven
stream factory lives in ``dscope.train.streams.factory`` and is not re-exported
here, because it depends on ``dscope.train.producer``.
"""

from __future__ import annotations

from dscope.train.streams.base import ActivationBatch, ActivationStream
from dscope.train.streams.double_buffer import (
    DoubleBufferActivationStream,
    flatten_activation,
)
from dscope.train.streams.multi_layer import MultiLayerActivationStream, MultiLayerProducerBatch
from dscope.train.streams.on_the_fly import OnTheFlyActivationStream

__all__ = [
    "ActivationBatch",
    "ActivationStream",
    "DoubleBufferActivationStream",
    "MultiLayerActivationStream",
    "MultiLayerProducerBatch",
    "OnTheFlyActivationStream",
    "flatten_activation",
]
