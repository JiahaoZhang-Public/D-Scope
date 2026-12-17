#!/usr/bin/env bash
# Run from the repository root. Each job streams one generator into 15 or 60 SAEs.
set -euo pipefail
stage=${1:-plan}
config=configs/paper/dictionaries
root=runs/dictionaries
if [[ -n ${2:-} && ! "$2" =~ ^(sana_sprint|nitro_1_pixart)_0\.6b__(layer_14|layers_02_08_20_26)$ ]]; then
    echo "Unknown training job: $2" >&2
    exit 2
fi
dscope train expand-units --protocol "$config/protocol.yaml" --out "$root/configs"
for file in "$root"/configs/*.yaml; do
    job=$(basename "$file" .yaml)
    if [[ -n ${2:-} && "$job" != "$2" ]]; then continue; fi
    case "$stage" in
        plan) dscope train multi --config "$file" --dry-run ;;
        train) dscope train multi --config "$file" ;;
        evaluate) dscope evaluate dictionary --config "$config/evaluation_${job%%_*}.yaml" \
            --training-run "$root/$job" --output-dir "$root/evaluation/$job" ;;
        *) echo 'Usage: bash scripts/dictionaries.sh [plan|train|evaluate] [job]' >&2; exit 2 ;;
    esac
done
