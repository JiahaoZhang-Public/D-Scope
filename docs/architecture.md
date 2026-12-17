# Code map

| Stage | Implementation |
| --- | --- |
| Collect visual tokens | [Model adapters](../src/dscope/models/) and [activation hooks](../src/dscope/hooks/) |
| Learn sparse features | [SAEs](../src/dscope/sae/), [training](../src/dscope/train/) and [evaluation](../src/dscope/evaluate/) |
| Retrieve a feature | [Image patches](../src/dscope/evidence/), [visual index](../src/dscope/index/) and [text matching](../src/dscope/retrieval/) |
| Apply an edit | [Decoder directions and masks](../src/dscope/steering/) and [recipe runner](../scripts/edit.py) |
| Measure effects | [FSGS-Bench](../src/dscope/bench/) and [applications](../src/dscope/applications/) |

[CLI commands](../src/dscope/cli/) call the library. The [experiment scripts](../scripts/)
combine stages for paper runs. `lint-imports` checks the dependency rules in
[pyproject.toml](../pyproject.toml).
