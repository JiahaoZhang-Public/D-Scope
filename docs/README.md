# D-Scope guides

| I want to… | Start here |
| --- | --- |
| Retrieve and score a blue door edit | [Pretrained SAE quickstart](../README.md#quickstart) |
| Run all five stages with a new SAE | [Small GPU run](reproduce.md#small-end-to-end-run) |
| Run an edit shown in the paper | [Pictures, YAML and commands](../paper/cases/README.md) |
| Train an SAE on my prompts | [Training cookbook](../examples/README.md#train-an-sae) |
| Inspect features or search by text | [Checkpoints and codebooks](codebooks.md) |
| Benchmark one pretrained SAE on all cases | [Full single-SAE run](../scripts/README.md#benchmark-one-sae) |
| Reproduce the feature readout | [Data and human labels](../configs/paper/nudity_readout/README.md) |
| Rebuild a result table | [Experiment commands](../scripts/README.md) |
| Understand the scoring protocol | [Reproduction notes](reproduce.md) |
| Find the implementation | [Code map](architecture.md) |

Run `dscope --help` for the command list and `dscope train run --help`
for a specific command. Training accepts YAML overrides such as `--sae.top_k 64`.

## Verification

The [development commands](../README.md#development) run the CPU checks.
For additional inputs see [GPU tests](../tests/gpu/README.md),
[reproduction tests](../tests/repro/README.md) and [plot comparisons](../tests/paper/README.md).
