"""FSGS-Bench (paper Sec. 4.3, Fig. 4, Tab. 1, App. D): the fine-grained single-feature steering benchmark.

- ``schema``, ``build``, ``data``: benchmark records, the spec compiler and the packaged data.
- ``cases``, ``runs``, ``io``, ``environments``: populations and fixed batches, the run-directory
  contract, run I/O, model environments.
- ``calibrate``: the benchmark population of the R(t) calibration.
- ``generate``: references, anchors, SAE-feature steering and Oracle Dense.
- ``metrics``, ``evaluate``: Region SigLIP Delta, LPIPS-out, masks, SAM 3 segmentation, the evaluators.
- ``selection``, ``summary``, ``tables``: per-sample strength selection, seed summaries, Tab. 1.

May import ``steering`` and every layer below it, plus ``dscope.hub``. Must
not import ``dscope.applications`` (independent sibling) or ``dscope.cli``.
"""
