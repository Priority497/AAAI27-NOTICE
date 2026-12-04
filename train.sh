#!/usr/bin/env bash
set -euo pipefail

# Example: DATASETS=cirr CIRR_PATH=/path/to/CIRR bash train.sh
DATASETS="${DATASETS:-fashioniq}"  # fashioniq, cirr, or "fashioniq cirr"
FASHIONIQ_PATH="${FASHIONIQ_PATH:-}"
CIRR_PATH="${CIRR_PATH:-}"
NOISE="${NOISE:-0.8}"
KAPPA="${KAPPA:-0.8}"
FASHIONIQ_LAMBDA="${FASHIONIQ_LAMBDA:-0.3}"
CIRR_LAMBDA="${CIRR_LAMBDA:-0.7}"
LR="${LR:-1e-5}"
BATCH_SIZE="${BATCH_SIZE:-128}"
SUBMIT_BATCH_SIZE="${SUBMIT_BATCH_SIZE:-128}"
NUM_EPOCHS="${NUM_EPOCHS:-10}"
SEED="${SEED:-42}"

CODE_DIR="${CODE_DIR:-$(dirname -- "${BASH_SOURCE[0]}")}"
EXP_DIR="${EXP_DIR:-exp}"
TRAIN_SCRIPT="${TRAIN_SCRIPT:-train_NOTICE.py}"
CIRR_SUBMIT_SCRIPT="${CIRR_SUBMIT_SCRIPT:-cirr_sub_BLIP2.py}"
PYTHON="${PYTHON:-python}"
DEVICE="${DEVICE:-cuda:0}"

cd -- "$CODE_DIR"
read -r -a datasets <<< "$DATASETS"
[[ ${#datasets[@]} -gt 0 ]] || { echo "Set DATASETS to fashioniq or cirr." >&2; exit 1; }
mkdir -p -- "$EXP_DIR/logs"
run_dir=$(mktemp -d "$EXP_DIR/run_$(date +%Y%m%d_%H%M%S)_XXXXXX")
exec > >(tee "$EXP_DIR/logs/${run_dir##*/}.log") 2>&1

for dataset in "${datasets[@]}"; do
    case "$dataset" in
        fashioniq)
            data_dir="${FASHIONIQ_PATH:?Set FASHIONIQ_PATH to the FashionIQ directory.}"
            path_arg=--fashioniq_path
            lambda=$FASHIONIQ_LAMBDA
            ;;
        cirr)
            data_dir="${CIRR_PATH:?Set CIRR_PATH to the CIRR directory.}"
            path_arg=--cirr_path
            lambda=$CIRR_LAMBDA
            [[ -f "$CIRR_SUBMIT_SCRIPT" ]] || { echo "Missing $CIRR_SUBMIT_SCRIPT" >&2; exit 1; }
            ;;
        *) echo "Unknown dataset: $dataset" >&2; exit 1 ;;
    esac

    data_dir=$(cd -- "$data_dir" && pwd -P)/
    model_dir="$run_dir/$dataset/noise_${NOISE}/kappa_${KAPPA}/lambda_${lambda}"
    mkdir -p -- "$model_dir"
    echo "Training $dataset. Output: $model_dir"
    "$PYTHON" "$TRAIN_SCRIPT" --dataset "$dataset" "$path_arg" "$data_dir" \
        --noise_ratio "$NOISE" --kappa "$KAPPA" --lambda "$lambda" --seed "$SEED" \
        --lr "$LR" --batch_size "$BATCH_SIZE" --num_epochs "$NUM_EPOCHS" \
        --device "$DEVICE" --model_dir "$model_dir"

    if [[ "$dataset" == cirr ]]; then
        "$PYTHON" "$CIRR_SUBMIT_SCRIPT" --model_dir "$model_dir" --cirr_path "$data_dir" \
            --device "$DEVICE" --batch_size "$SUBMIT_BATCH_SIZE"
        for metric in recall recall_subset; do
            file="$model_dir/CIRR_pred_ranks_${metric}_best_model.json"
            [[ -s "$file" ]] || { echo "Missing or empty submission: $file" >&2; exit 1; }
        done
    fi
done
echo "Results: $run_dir"
