#!/usr/bin/env bash
# End-to-end SANA-Sprint example. Use a new output directory for each run.
set -euo pipefail
out=${1:-runs/quickstart}
mkdir -p "$(dirname "$out")"
mkdir "$out"
protocol=configs/paper/steering_benchmark/run.yaml
checkpoint="$out/train/checkpoints/sae_checkpoint.pt"
index="$out/index/manifest.json"

# Reserve the first 16 development prompts for calibration and the next 16 for visual evidence.
python - "$out" <<'PY'
import json
import random
import sys
from pathlib import Path
from dscope.bench.data import load_benchmark

dev = [c for c in load_benchmark() if c.split == "dev"]
pool = dev[16:]
random.Random(0).shuffle(pool)
for name, cases in [("evidence", pool[:16]), ("train", pool[16:])]:
    with (Path(sys.argv[1]) / f"{name}.jsonl").open("w") as f:
        for case in cases:
            print(json.dumps({"id": case.case_id, "prompt": case.source_prompt}), file=f)
PY

dscope train run --config examples/configs/train_sana.yaml --output-dir "$out/train" \
    --data.prompt_path "$out/train.jsonl" --sae.expansion_factor 2 \
    --train.steps 100 --validation.every_steps 50 --checkpoint.every_steps 100 --checkpoint.keep_optimizer false

dscope evidence cache --protocol configs/paper/visual_index/catalog.yaml \
    --environment sana_distilled_steps1 --prompts "$out/evidence.jsonl" --all-prompts \
    --image-count 16 --prompt-batch-size 4 --output "$out/cache" > "$out/cache.yaml"

dscope index build --cache-manifest "$out/cache/manifest.json" --unit-id sana_topk \
    --checkpoint "$checkpoint" --checkpoint-sha256 "$(sha256sum "$checkpoint" | cut -d ' ' -f1)" \
    --encoder-revision dd658faac399427308559e2c3ac1e99cbe43845d --top-units 4 \
    --feature-batch-size 16 --output "$out/index"

# The held-out prompt and its mask are paired at seed 0. Retrieve the direction from our own SAE.
query=(--index "$index" --query "blue front door" --contrastive "front door")
dscope retrieve "${query[@]}" --top-k 5 | tee "$out/retrieval.json"
dscope bench calibrate --protocol "$protocol" --environment sana_student_default \
    --limit 16 --seeds 0 --output "$out/rms.json"
dscope steer --protocol "$protocol" --environment sana_student_default --residual-rms "$out/rms.json" \
    --sae "$checkpoint" "${query[@]}" --mask examples/edits/masks/blue-front-door.png \
    --prompt "a house with a front door with a small front garden" --seed 0 \
    --rho 0 --rho 0.1 --rho 0.3 --output-dir "$out/steer"
python -m scripts.score_edit "$out/steer"
