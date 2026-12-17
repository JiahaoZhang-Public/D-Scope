#!/usr/bin/env bash
# Run from the repository root with the bench extra and Hugging Face access.
set -euo pipefail

unit=sana_sprint_0.6b__layer_14__mean_center_mean__topk
out=${1:-runs/blue-door}
python scripts/download.py "$unit" --index

mkdir -p "$out"
query=(--index "data/indexes/units/$unit/manifest.json" --query "blue front door" --contrastive "front door")
dscope retrieve "${query[@]}" --top-k 5 | tee "$out/retrieval.json"

# Steer with the top match of the same query. Zero strength is the control.
dscope steer --sae "data/sae/units/$unit/best.pt" "${query[@]}" \
    --protocol configs/paper/steering_benchmark/run.yaml --environment sana_student_default \
    --residual-rms configs/steering_eval/sana_student_rms.json --mask examples/edits/masks/blue-front-door.png \
    --prompt "a house with a front door with a small front garden" --seed 0 \
    --rho 0 --rho 0.15 --rho 0.30 --output-dir "$out/steer"
python -m scripts.score_edit "$out/steer"
