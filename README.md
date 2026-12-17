<div align="center">

<img src="docs/assets/teaser.jpg" width="100%" alt="D-Scope steers local attributes in generated images">

# D-Scope

**Decomposing and Steering Diffusion Transformers with Sparse Autoencoders**

**ICLR 2027**

Xinyue Xu · Jiahao Zhang · Lijie Hu · Peter Hase · Hao Wang

[Paper](https://arxiv.org/abs/2609.39625) · [Project](https://jiahaozhang-public.github.io/d-scope/) · [Live demo](https://jiahaozhang2003-d-scope-live.hf.space/) · [Pretrained SAEs](https://huggingface.co/collections/jiahaozhang2003/d-scope-sae-checkpoints-6b1fab2d784b49c1a052ff79) · [Visual indexes](https://huggingface.co/collections/jiahaozhang2003/d-scope-visual-codebooks-6b1fab2fbd067548dbe40c82) · [Citation](CITATION.cff)

[![Code license](https://img.shields.io/badge/code-MIT-263449)](LICENSE)
[![FSGS-Bench license](https://img.shields.io/badge/FSGS--Bench-CC_BY_4.0-235ab0)](benchmarks/fsgs/DATASHEET.md)
![Python](https://img.shields.io/badge/Python-3.10%E2%80%933.12-263449)
[![Edit cookbook](https://img.shields.io/badge/examples-edit_cookbook-19745e)](paper/cases/README.md)

</div>

D-Scope learns sparse features from the visual tokens of SANA-Sprint and Nitro-1-PixArt.
Search for a feature by describing an edit, then apply its decoder direction inside a mask.

## Quickstart

**Turn the front door blue.** The [example](examples/blue_door.sh) downloads a pretrained SAE and
its visual index, retrieves the top match for `blue front door − front door`, steers the
door region and scores the edit. The two oracles are paper references.

| Source | Oracle Prompt | Oracle Dense | D-Scope |
| --- | --- | --- | --- |
| ![House before editing](paper/cases/door-source.png) | ![Target prompt regeneration](paper/cases/door-oracle_prompt.png) | ![Paired dense activation edit](paper/cases/door-oracle_dense.png) | [![Single-feature edit](paper/cases/door-dscope.png)](examples/blue_door.sh) |
| Paper LPIPS-out ↓ | 0.4557 | 0.0496 | 0.0624 |

Use Python 3.10–3.12, a BF16-capable CUDA GPU and matching PyTorch and torchvision.
Sign in with access to the [SAE](https://huggingface.co/jiahaozhang2003/D-Scope-SAE-SANA-Sprint) and [index](https://huggingface.co/datasets/jiahaozhang2003/D-Scope-Codebook-SANA-Sprint).

```bash
git clone https://github.com/JiahaoZhang-Public/D-Scope.git
cd D-Scope
python -m pip install -e '.[bench]'
hf auth login
bash examples/blue_door.sh
```

Open `runs/blue-door/steer/images/` and `runs/blue-door/steer/scores.json`.
[Compare the three strengths](examples/README.md#blue-front-door) or
[try a small training run with public models](docs/reproduce.md#small-end-to-end-run).

## At a glance

| Resource | What it contains | Start here |
| --- | --- | --- |
| [150 SAEs](https://huggingface.co/collections/jiahaozhang2003/d-scope-sae-checkpoints-6b1fab2d784b49c1a052ff79) | Two generators, five layers, five input settings and three SAE families | [Download a checkpoint](docs/codebooks.md) |
| [30 visual indexes](https://huggingface.co/collections/jiahaozhang2003/d-scope-visual-codebooks-6b1fab2fbd067548dbe40c82) | Text search over layer-14 features | [Retrieval notebook](examples/retrieve_and_steer.ipynb) |
| [FSGS-Bench](https://huggingface.co/datasets/jiahaozhang2003/D-Scope-FSGS-Bench) | 1,000 editing cases across 100 concepts | [Benchmark one SAE](scripts/README.md#benchmark-one-sae) |
| [Edit cookbook](paper/cases/README.md) | Seven edits with prompts, masks and settings | [Run a recipe](examples/README.md#run-an-edit) |
| [Style suppression](examples/README.md#suppress-a-style) | Targeted edits and mismatched controls | [Style classifiers](https://huggingface.co/collections/jiahaozhang2003/d-scope-style-suppression-6b1fb1e52fdae51d8ac0f730) |
| [Feature readout](configs/paper/nudity_readout/README.md) | Saved activations and human labels for 200 images | [Access by approval](https://huggingface.co/datasets/jiahaozhang2003/D-Scope-Readout-SANA-Sprint) |

The [28-layer SANA extension](https://huggingface.co/jiahaozhang2003/D-Scope-SAE-SANA-Sprint-AllLayers) provides additional TopK SAEs.
The readout includes optional images with synthetic adult nudity. The default analysis skips them.

## What can one feature change?

Both examples use the same **red dress** feature. The middle columns show each
feature separately, and the last column applies both in one generation.

### Compose color and pattern on one object

| Source | Red dress | Striped dress | Both |
| --- | --- | --- | --- |
| ![Original dress](paper/cases/dress-source.png) | ![Only the red feature](paper/cases/dress-edit1.png) | ![Only the stripe feature](paper/cases/dress-edit2.png) | [![Red striped dress](paper/cases/dress-both.png)](examples/edits/red-striped-dress.yaml) |

Both directions use the dress mask. The color comes from feature **18145** at ρ = 0.15
and the stripes from **8064** at ρ = 0.30. [See the patches behind each choice](paper/cases/one-region.jpg).

### Edit two regions in the same scene

> Put her in a red dress and dye her hair yellow, but keep the park as it is.

| Source | Red dress | Yellow hair | Both |
| --- | --- | --- | --- |
| ![Original park scene](paper/cases/hair-source.png) | ![Dress edit](paper/cases/hair-edit1.png) | ![Hair edit](paper/cases/hair-edit2.png) | [![Dress and hair edited together](paper/cases/hair-both.png)](examples/edits/red-dress-yellow-hair.yaml) |

Here **18145** acts on the dress and **16647** acts on the hair, both at ρ = 0.15.
[From request to edits](paper/cases/intent.jpg) shows the two text queries and masks.

The authors chose the two-feature examples and strengths by inspection.
[Browse all seven fixed recipes](paper/cases/README.md) or [run an edit](examples/README.md#run-an-edit).

## Train an SAE

For a CPU example with synthetic activations, run `python -m pip install -e .` followed by
`python examples/minimal_train.py`. For a GPU run, put at least two captions in
`data/prompts.jsonl`, one per line.

```jsonl
{"prompt": "A red bicycle leaning against a garden wall"}
{"prompt": "A ceramic cup on a wooden table"}
```

```bash
dscope train run --config examples/configs/train_sana.yaml --output-dir runs/my_sae
dscope codebook export --sae runs/my_sae --out runs/my_sae.safetensors
```

[Configure training](examples/configs/train_sana.yaml) · [Index your SAE](docs/codebooks.md#index-your-own-sae) · [Search decoder directions](examples/codebook.ipynb) · [Paper training jobs](configs/paper/dictionaries/README.md)

![SAE training, visual evidence, retrieval and masked intervention](docs/assets/framework.png)

## Reproduce the experiments

Run the [full benchmark for one SAE](scripts/README.md#benchmark-one-sae) on a GPU,
or rebuild the paper's tables and figures from the included scores on CPU.

```bash
python -m pip install -e '.[paper,bench]'
python -m scripts.analysis
python -m paper.render all --out build/paper
```

[All experiments](scripts/README.md) · [Training and steering data](https://huggingface.co/collections/jiahaozhang2003/d-scope-training-and-steering-6b1fb1e072765c22dba7f013) · [Feature atlas](https://huggingface.co/collections/jiahaozhang2003/d-scope-feature-atlas-6b1fb1e3e518af92e6a649c5) · [Notebooks](examples/README.md#notebooks) · [Guides](docs/README.md)

## License and citation

The code is available under [MIT](LICENSE). The [FSGS-Bench cases and specifications](benchmarks/fsgs/DATASHEET.md)
are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Other models and datasets have their own terms. Cite D-Scope using [CITATION.cff](CITATION.cff).

## Development

```bash
python -m pip install -e '.[dev,bench,paper,notebooks]'
ruff check .
ruff format --check .
mypy src
mypy paper
lint-imports
pytest -m "not gpu and not repro and not network"
```

See [verification](docs/README.md#verification) for GPU and artifact-dependent tests.
