#!/usr/bin/env bash
set -euo pipefail

if (( $# != 2 )); then
    echo "Usage: bash run_cirr_test.sh MODEL_DIR CIRR_PATH" >&2
    exit 2
fi

# Resolve both input paths before switching to the project directory.
unset CDPATH
model_dir=$(cd -- "$1" && pwd -P)
cirr_path=$(cd -- "$2" && pwd -P)
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

exec "${PYTHON:-python}" cirr_sub_BLIP2.py \
    --model_dir "$model_dir" --cirr_path "${cirr_path%/}/"
