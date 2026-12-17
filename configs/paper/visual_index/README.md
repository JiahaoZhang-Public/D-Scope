# Visual index (App. C, Tab. 6)

`catalog.yaml` holds the feature-catalog construction settings shared by the
30 layer-14 dictionaries of the steering benchmark: the one-step generator
environments of the shared catalog corpus, the SigLIP 2 encoder, and the
evidence, card and index rules. The released catalogs are
`jiahaozhang2003/D-Scope-Codebook-SANA-Sprint` and
`jiahaozhang2003/D-Scope-Codebook-Nitro-1-PixArt` at the revisions listed
under `releases`.

Per generator (`sana_distilled_steps1`, `nitro_distilled_steps1`) and SAE:

```bash
C=configs/paper/visual_index/catalog.yaml
dscope evidence cache --protocol $C --environment sana_distilled_steps1 \
    --prompts data/laion_coco_prompts_500k.jsonl --output cache/sana \
    --image-count 10000 --prompt-batch-size 8 --generation-seed-offset 20000
dscope evidence collect --cache-manifest cache/sana/manifest.json --unit-id <unit_id> \
    --checkpoint <best.pt> --checkpoint-sha256 <sha256> \
    --encoder-revision dd658faac399427308559e2c3ac1e99cbe43845d \
    --feature-start 0 --feature-end 18432 --top-units 64 --crop-scale 4.0 --output shards/<unit_id>
dscope evidence finalize --shard shards/<unit_id> --output catalog/<unit_id>
```

The prompts are the SAE training corpus (see
[`../dictionaries/README.md`](../dictionaries/README.md)); the cache uses its
evaluation split. Each unit's `manifest.json` records its indexed-feature count
(Tab. 7).
