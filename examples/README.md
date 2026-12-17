# D-Scope cookbook

Run commands from the repository root.

## Blue front door

Follow the [GPU setup and Hugging Face login instructions](../README.md#quickstart), then run

```bash
bash examples/blue_door.sh
```

The [script](blue_door.sh) downloads the layer-14 mean-centered TopK SAE and visual index.
Both retrieval and steering use `--query "blue front door" --contrastive "front door"`.
The [paper example](../paper/cases/README.md#what-changed-outside-the-door) retrieved feature **4846**.
Check the first match in `runs/blue-door/retrieval.json` against `steer/summary.json` in the same run.

Compare `steer/images/` with `steer/scores.json`. Higher regional SigLIP gain means better
alignment with the target. Lower LPIPS-out means less change outside the mask.

| ρ | Setting | Reference SigLIP Δ ↑ | Reference LPIPS-out ↓ |
| ---: | --- | ---: | ---: |
| 0 | Unchanged control | 0 | 0 |
| 0.15 | Best regional score in the paper sweep | 0.0874 | 0.0335 |
| 0.30 | Fixed strength shown in the figure | 0.0864 | 0.0624 |

The script uses the bundled mask and seed 0. Pixels and scores can vary across setups.
Pass a different output directory to keep another run, e.g. `bash examples/blue_door.sh runs/second`.

## Run an edit

Open a recipe to see its prompt, seed, mask, feature IDs and strengths.
The seven recipes use the two-step SANA-Sprint student and the same layer-14 TopK SAE.
A BF16-capable CUDA GPU and [checkpoint access](../docs/codebooks.md) are required. The first run
downloads the generator and SAE. The masks are included.

[Choose a picture](../paper/cases/README.md) or start with [red stripes](edits/red-striped-dress.yaml).

| Prompt | Seed | Mask | Features and strengths |
| --- | ---: | --- | --- |
| a woman wearing a dress standing in a sunlit park | 2 | [Dress](edits/masks/red-striped-dress.png) | Red 18145 (0.15), stripes 8064 (0.30) |

```bash
hf auth login
python -m scripts.edit examples/edits/red-striped-dress.yaml
```

Open `runs/edits/red-striped-dress/` to compare `source.png`, `first.png`,
`second.png` and `both.png`. A single edit writes `source.png` and `edited.png`.
Pass several YAML paths to load the model once.

**Try a variation.** Copy the YAML beside the original and change `rho`.
The numeric `feature` selects the direction. `target` and `region` describe it.
For a new scene supply a matching mask, white where the edit applies.
For a new concept, [retrieve a feature](../docs/codebooks.md#search-by-text).

## Suppress a style

Keep the prompt and seed fixed. The targeted edit suppresses one SAE feature.
The control uses the next style in the [paper protocol](../configs/paper/style_suppression/common10.yaml). Each paper image shows the predicted label and the probability of the **original** style. Fresh renders can score differently.

| Recipe | Original | Targeted | Mismatched control |
| --- | --- | --- | --- |
| [Mosaic · SANA-Sprint](style/mosaic-cats.yaml) | ![Mosaic cats](../paper/cases/style/01-baseline.jpg)<br>Mosaic · 99.9929% | ![Mosaic suppressed](../paper/cases/style/01-targeted.jpg)<br>Dapple · 0.0055% | ![Neon Lines control](../paper/cases/style/01-mismatched.jpg)<br>Mosaic · 99.9930% |
| [Pencil Drawing · Nitro](style/pencil-cats.yaml) | ![Pencil drawing of cats](../paper/cases/style/03-baseline.jpg)<br>Pencil Drawing · 99.9991% | ![Pencil drawing suppressed](../paper/cases/style/03-targeted.jpg)<br>Pastel · 1.6568% | ![Pop Art control](../paper/cases/style/03-mismatched.jpg)<br>Pencil Drawing · 99.9991% |

```bash
python -m pip install -e '.[suppression]'
hf auth login
python -m scripts.suppress examples/style/mosaic-cats.yaml
python -m scripts.suppress examples/style/pencil-cats.yaml
```

These commands generate and score three images on a BF16-capable CUDA GPU.
Add `--paper` to score the pictures above without the generator or SAE. This also works on CPU.
Both modes need access to the [trained style classifiers](https://huggingface.co/collections/jiahaozhang2003/d-scope-style-suppression-6b1fb1e52fdae51d8ac0f730).

`PASS` means only the targeted image lost the original style's top-1 label.
Check `runs/style/<recipe>/scores.csv` or `paper-scores.csv` for the predicted
classes and target probabilities. [Visible traces can remain](../paper/cases/style/README.md#incomplete-suppression)
even when the classifier changes its prediction.

## Train an SAE

On CPU, train a small TopK SAE without downloads.

```bash
dscope train run --config examples/configs/minimal_train.yaml --output-dir runs/tiny
dscope evaluate checkpoint --sae runs/tiny
```

On CUDA, put one caption per line in `data/prompts.jsonl`. The [example config](configs/train_sana.yaml)
reserves 5% for validation, rounded to at least one prompt. Supply at least two captions.

```jsonl
{"prompt": "A red bicycle leaning against a garden wall"}
{"prompt": "A ceramic cup on a wooden table"}
```

```bash
dscope train run --config examples/configs/train_sana.yaml --output-dir runs/my_sae
dscope codebook export --sae runs/my_sae --out runs/my_sae.safetensors
```

## Notebooks

```bash
python -m pip install -e '.[notebooks]'
jupyter lab examples/
```

| Notebook | Run on |
| --- | --- |
| [`quickstart.ipynb`](quickstart.ipynb) | CPU |
| [`codebook.ipynb`](codebook.ipynb) | CPU |
| [`benchmark_results.ipynb`](benchmark_results.ipynb) | CPU |
| [`retrieve_and_steer.ipynb`](retrieve_and_steer.ipynb) | CUDA |

For automatic segmentation install `.[sam3]` and obtain access to `facebook/sam3`.
For whole-image steering use `DSCOPE_EXAMPLE_MASK=none jupyter lab examples/`.
