"""Style suppression (paper Fig. 8a/c, App. F): feature selection, prompts, metrics, runner, style classifier.

Modules:

- ``prompts``: UnlearnCanvas style/object vocabularies and prompt builders.
- ``selection``: SAeUron concept specificity, feature selection, gates and scaling factors.
- ``intervention``: the activation-gated latent scaling rule on SAE codes.
- ``metrics``: UnlearnCanvas UA / IRA / CRA rows and their aggregation.
- ``runner``: the paper's protocol (``dscope suppress plan | generate | evaluate``).
- ``classifier``: generator-specific style classifiers (``dscope suppress classifier``).
- ``aggregate``: the paper's style-suppression tables (``dscope suppress aggregate``).
- ``resources``: the pinned UnlearnCanvas anchor prompts, downloaded on demand.

Part of ``dscope.applications``; follows the same import rules.
"""

from __future__ import annotations

from dscope.applications.suppression._io import load_yaml as load_config

__all__ = ["load_config"]
