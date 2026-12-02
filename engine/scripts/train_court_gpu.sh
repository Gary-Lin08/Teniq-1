#!/usr/bin/env bash
set -euo pipefail

if (( $# < 3 )); then
    printf 'Usage: %s DATASET_DIR PRIVATE_AUDIT_DIR OUTPUT_DIR [train-court options]\n' "$0" >&2
    exit 2
fi
dataset_dir=$1
audit_dir=$2
output_dir=$3
shift 3
engine_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
export PYTHONPATH="$engine_dir${PYTHONPATH:+:$PYTHONPATH}"
export CUBLAS_WORKSPACE_CONFIG=${CUBLAS_WORKSPACE_CONFIG:-:4096:8}
exec "${PYTHON_BIN:-python3}" -m tennis_engine train-court \
    --data "$dataset_dir" --labels "$audit_dir" --out "$output_dir" --device cuda \
    --epochs 20 --batch 8 --workers 4 "$@"
