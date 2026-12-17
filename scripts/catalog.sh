#!/usr/bin/env bash
# Build a visual codebook for one paper unit. Share the cache across units of the same generator.
set -euo pipefail
unit=${1:?Pass a layer-14 unit ID}
checkpoint=${2:?Pass its best.pt}
case "$unit" in
    sana_sprint_*) env=sana_distilled_steps1 ;;
    nitro_1_pixart_*) env=nitro_distilled_steps1 ;;
    *) echo "Unknown generator for $unit" >&2; exit 2 ;;
esac
root=runs/visual_index
cache="$root/cache/$env"
if [[ ! -f "$cache/manifest.json" ]]; then
    dscope evidence cache --protocol configs/paper/visual_index/catalog.yaml --environment "$env" \
        --prompts data/laion_coco_prompts_500k.jsonl --image-count 10000 --output "$cache"
fi
dscope evidence collect --cache-manifest "$cache/manifest.json" --unit-id "$unit" --checkpoint "$checkpoint" \
    --checkpoint-sha256 "$(shasum -a 256 "$checkpoint" | cut -d ' ' -f1)" \
    --encoder-revision dd658faac399427308559e2c3ac1e99cbe43845d --feature-start 0 --feature-end 18432 \
    --output "$root/shards/$unit/00000"
dscope evidence finalize --shard "$root/shards/$unit/00000" --output "$root/catalogs/$unit"
