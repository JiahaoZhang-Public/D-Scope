#!/usr/bin/env bash
# The classifier and readout datasets are separate from the SAE checkpoints.
set -euo pipefail
c=configs/paper/style_suppression
run=runs/style
case ${1:-} in
    classifier)
        for model in sana nitro; do
            for stage in generate prepare; do
                dscope suppress classifier "$stage" --config "$c/classifier.yaml" --output "$run" --model "$model"
            done
            dscope suppress classifier train --config "$c/classifier.yaml" --output "$run" --model "$model" --wandb-mode disabled
        done ;;
    style)
        : "${SAE_ROOT:?Directory with sana/ and nitro/ checkpoint trees}"
        : "${OBJECT_CLASSIFIER:?UnlearnCanvas object classifier checkpoint}"
        for model in sana nitro; do
            args=(--config "$c/common10.yaml" --units "$c/units.yaml" --output "$run/$model" --model "$model")
            style="$run/classifiers/$model/best.pt"
            if [[ -n ${STYLE_MODELS:-} ]]; then style="$STYLE_MODELS/$model/model.pt"; fi
            classifiers=(--style-classifier "$style" --object-classifier "$OBJECT_CLASSIFIER")
            dscope suppress generate --stage baseline "${args[@]}" --checkpoints-root "$SAE_ROOT"
            dscope suppress evaluate --stage baseline "${args[@]}" "${classifiers[@]}"
            dscope suppress generate --stage interventions "${args[@]}" --checkpoints-root "$SAE_ROOT"
            dscope suppress evaluate --stage full "${args[@]}" "${classifiers[@]}"
        done
        dscope suppress aggregate --output "$run/tables" --summary "$run"/{sana,nitro}/metrics/summary.csv \
            --predictions "$run"/{sana,nitro}/metrics/predictions.csv \
            --baseline-gate "sana=$run/sana/metrics/sana/baseline_gate.json" \
            --baseline-gate "nitro=$run/nitro/metrics/nitro/baseline_gate.json" ;;
    readout)
        out=${2:-runs/readout}
        mkdir -p "$out"
        if [[ -z ${READOUT_DATA:-} ]]; then
            unit=sana_sprint_0.6b__layer_14__mean_center_mean__vanilla_l1
            python scripts/download.py "$unit" --index
            hf download jiahaozhang2003/D-Scope-Readout-SANA-Sprint --repo-type dataset \
                --exclude 'generated/images/*' --local-dir data/readout
            SAE="data/sae/units/$unit/best.pt"
            INDEX="data/indexes/units/$unit/manifest.json"
            READOUT_DATA=data/readout/generated
            labels=data/readout/annotations.csv
            image_scores=data/readout/image_scores.csv
        else
            : "${SAE:?Readout checkpoint path}" "${INDEX:?Visual index manifest}"
            labels="$READOUT_DATA/labels.csv"
            image_scores=
        fi
        args=(--config configs/paper/nudity_readout/readout.yaml)
        dscope readout select-text "${args[@]}" --catalog "$INDEX" --output "$out/text.json"
        args+=(--index "$READOUT_DATA/index.csv")
        dscope readout pool "${args[@]}" --checkpoint "$SAE" --output "$out/scores.safetensors"
        if [[ -z "$image_scores" ]]; then
            image_scores="$out/image_scores.csv"
            dscope readout image-baseline "${args[@]}" --output "$image_scores"
        fi
        args+=(--labels "$labels" --scores "$out/scores.safetensors")
        dscope readout select-discovery "${args[@]}" --output "$out/discovery.json"
        args+=(--discovery-selection "$out/discovery.json")
        dscope readout evaluate "${args[@]}" --text-selection "$out/text.json" --image-scores "$image_scores" --output "$out/results.json"
        dscope readout k-sensitivity "${args[@]}" --output "$out/k_sensitivity" ;;
    *) echo 'Usage: bash scripts/applications.sh classifier|style|readout' >&2; exit 2 ;;
esac
