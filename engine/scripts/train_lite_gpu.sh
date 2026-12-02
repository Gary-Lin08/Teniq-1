#!/usr/bin/env bash
set -euo pipefail

if (( $# < 2 )); then
    printf 'Usage: %s DATASET_DIR OUTPUT_DIR [train-tracknet options]\n' "$0" >&2
    exit 2
fi
dataset_dir=$1
output_dir=$2
shift 2
engine_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
export PYTHONPATH="$engine_dir${PYTHONPATH:+:$PYTHONPATH}"
export CUBLAS_WORKSPACE_CONFIG=${CUBLAS_WORKSPACE_CONFIG:-:4096:8}
exec "${PYTHON_BIN:-python3}" -m tennis_engine train-tracknet \
    --data "$dataset_dir" --out "$output_dir" --device cuda --arch lite \
    --epochs 15 --batch 4 --workers 4 "$@"
