"""D-Scope: decomposing and steering diffusion transformers with sparse autoencoders.

Subpackages follow the paper pipeline (train, evaluate, evidence, index,
retrieval, steering, then bench and applications). The import layering between
them is enforced by import-linter; see ``docs/architecture.md``.
"""

__version__ = "1.0.0"

__all__ = ["__version__"]
