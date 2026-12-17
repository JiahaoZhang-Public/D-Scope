#!/usr/bin/env bash
# Run one SAE, all 33 method groups, or just the SANA student inputs.
set -euo pipefail
config=configs/paper/steering_benchmark
stage=${1:-all}
root=runs
case "$stage" in
    single)
        selected=${2:-sana_sprint_0.6b__layer_14__mean_center_mean__topk}
        family=$(awk -v id="$selected" '$2=="family:" {family=$3} $1=="unit_id:" && $2==id {print family}' "$config/units.yaml")
        if [[ -z "$family" ]]; then
            echo "Choose a layer-14 SAE from $config/units.yaml" >&2
            exit 2
        fi
        env=${3:-${family}_student_default}
        case "$family/$env" in
            sana/sana_student_default|sana/sana_teacher_default|nitro/nitro_student_default) ;;
            *) echo "Incompatible model environment for $selected" >&2; exit 2 ;;
        esac
        environments=("$env")
        root="runs/benchmark-single/$selected/$env" ;;
    inputs) environments=(sana_student_default) ;;
    all) environments=(sana_student_default nitro_student_default sana_teacher_default) ;;
    *) echo 'Usage: bash scripts/benchmark.sh single [UNIT [ENVIRONMENT]] | inputs | all' >&2; exit 2 ;;
esac
for env in "${environments[@]}"; do
    family=${env%%_*}
    data="data/$family-layer14"
    if [[ "$env" == sana_teacher_default ]]; then refs=data/teacher-layer14; else refs="$data"; fi
    if [[ "$stage" == single ]]; then
        data=data
        refs="$root"
    fi
    rms="$refs/calibration/residual-rms.json"
    mkdir -p "$refs/calibration"
    common=(--protocol "$config/run.yaml" --environment "$env")
    units=()
    if [[ "$stage" == single ]]; then
        units=("$selected")
    elif [[ "$stage" == inputs ]]; then
        while read -r unit; do units+=("$unit"); done < <(python -c 'from scripts.steering_eval.common import UNITS; print(*UNITS, sep="\n")')
    else
        while read -r unit; do units+=("$unit"); done < <(awk -v f="$family" '$1=="-" && $2=="family:" {on=($3==f)} on && $1=="unit_id:" {print $2}' "$config/units.yaml")
        [[ ${#units[@]} == 15 ]]
    fi
    python scripts/download.py --out "$data" --index "${units[@]}"
    dscope bench calibrate "${common[@]}" --seeds 0 --output "$rms"
    paths=()
    for unit in "${units[@]}"; do
        paths+=(--unit "$unit" --sae "$data/sae/units/$unit/best.pt" --feature-index "$data/indexes/units/$unit/manifest.json")
    done
    for seed in 0 1 2; do
        ref="$refs/references/seed-$seed"
        dscope bench generate "${common[@]}" --method references --seeds "$seed" --run "$ref"
        dscope bench masks --run "$ref" --seeds "$seed" --seg-revision 3c879f39826c281e95690f02c7821c4de09afae7 \
            --prompt-aliases "$config/segmentation_aliases.yaml" --batch-size 4
        if [[ "$stage" == inputs ]]; then continue; fi
        run="$root/benchmark/seed-$seed/$env"
        score=("${common[@]}" --seeds "$seed" --references-run "$ref" --run "$run" --score --score-buffer-size 1000 --lpips-batch-size 32)
        sweep=(--residual-rms "$rms" --rhos 0.05 0.1 0.15 0.2 0.3 0.4 0.5 0.75 1.0 1.5 --no-images)
        for strategy in direct contrastive; do
            dscope bench generate "${score[@]}" "${sweep[@]}" --method sae_single_feature \
                --units "$config/units.yaml" "${paths[@]}" --retrieval-strategy "$strategy"
        done
        dscope bench generate "${score[@]}" "${sweep[@]}" --method steering_vector
        dscope bench generate "${score[@]}" --method anchors
        dscope bench select --per-sample --split all --results "$run/metrics" --out "$root/selected/seed-$seed/$env"
    done
done
if [[ "$stage" != inputs ]]; then
    dscope bench summarize-seeds --selected-root "$root/selected" --out "$root/summary"
fi
if [[ "$stage" == all ]]; then
    dscope bench table --summary runs/summary/method_summary.csv --layout "$config/tables.yaml" --out runs/summary/main.tex
fi
