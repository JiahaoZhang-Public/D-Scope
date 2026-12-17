# Golden equivalence tests

`fixtures/` holds outputs of the reference implementation on small fixed-seed inputs.

Tests use the `golden` fixture (`golden_support.GoldenStore`):

```python
def test_topk_forward(golden):
    case = golden.case("sae/topk__none/forward")
    inputs = case.inputs()  # dict of tensors or JSON, fed verbatim
    actual = {...}  # run the ported dscope code on `inputs`
    golden.check(case, actual)  # applies the case's compare spec
```

Compare specs, per case in `fixtures/MANIFEST.json` (format `dscope-golden.v1`):

- `exact`: bitwise tensors, deep-equal JSON.
- `allclose(atol, rtol)`: floats within `1e-5` (float32 kernels, unstored
  `torch.randn` draws) or `1e-4` (training); integers, bools, strings exact.
- `informational` files or keys: not compared (e.g. float32 digests).
- `raw` outputs: byte for byte; below Python 3.12 a raw CSV may match cell by
  cell within `1e-12` (`statistics.stdev` rounding).

`test_fixture_integrity.py` checks every file against its manifest checksum.

Runners (cases): `test_foundation.py` (`sae` 28, `train` 12, `hooks` 3, `data`
2), `test_steering.py` (26), `test_bench.py` (9), `test_suppression.py` (7),
`test_evaluate.py`, `test_evidence_index_retrieval.py`, `test_units.py` (5
each), `test_hub.py`, `test_readout.py` (1 each). Model-backed:
`test_models_checkpoints.py` (3, marker `repro`), `test_models_text.py` and
`test_models_generation.py` (1 each, marker `gpu`). The generator's fakes and
toy recipes are re-implemented in `golden_foundation_support.py` and
`golden_evidence_support.py`.

Generated 2026-09-29 on x86_64 Linux, torch 2.8.0+cu128; model-backed groups
on an NVIDIA RTX A6000.
