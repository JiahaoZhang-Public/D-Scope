# Checkpoints and codebooks

[150 SAEs](https://huggingface.co/collections/jiahaozhang2003/d-scope-sae-checkpoints-6b1fab2d784b49c1a052ff79) · [30 visual indexes](https://huggingface.co/collections/jiahaozhang2003/d-scope-visual-codebooks-6b1fab2fbd067548dbe40c82) · [Dictionary metrics](../paper/data/dictionary_metrics.csv)

Sign in with `hf auth login`. Run `python scripts/download.py --list` for unit IDs.
Only layer 14 has visual indexes. Omit `--index` for other layers.

```bash
unit=sana_sprint_0.6b__layer_14__mean_center_mean__topk
python scripts/download.py "$unit" --index
```

## Search by text

The index ranks features by similarity to their top image patches.
Add `--contrastive dress` to emphasize the color.

```bash
index="data/indexes/units/$unit/manifest.json"
dscope retrieve --index "$index" --query "red dress" --contrastive "dress" --top-k 5
```

## Find similar directions

```bash
dscope codebook export --sae "data/sae/units/$unit/best.pt" --out runs/decoder.safetensors
dscope codebook neighbors --codebook runs/decoder.safetensors --feature 18145
```

Decoder row numbers are feature IDs within one SAE. Keep the original checkpoint
for encoding and steering. See the [Python example](../examples/codebook.ipynb).

## Index your own SAE

Use the [training example](../README.md#train-an-sae) and a separate JSONL file
of 16 or more evidence prompts. The index unit ID must match `experiment.name`
in the training config. Single-SAE training writes this ID starting in v1.4.0.
Use a new directory for each cache and index.

```bash
ckpt=runs/my_sae/checkpoints/sae_checkpoint.pt
dscope evidence cache --protocol configs/paper/visual_index/catalog.yaml \
    --environment sana_distilled_steps1 --prompts data/evidence.jsonl --all-prompts \
    --image-count 16 --prompt-batch-size 4 --output runs/my_cache
dscope index build --cache-manifest runs/my_cache/manifest.json --unit-id sana_topk \
    --checkpoint "$ckpt" --checkpoint-sha256 "$(sha256sum "$ckpt" | cut -d ' ' -f1)" \
    --encoder-revision dd658faac399427308559e2c3ac1e99cbe43845d --top-units 4 --output runs/my_index
dscope retrieve --index runs/my_index/manifest.json --query "blue front door" --contrastive "front door"
```

`--all-prompts` reads the requested rows in file order. The default uses the
paper's 2.5% evaluation split. Both examples use layer 14. Keep the generator
and hook consistent with your SAE when changing the configuration.
