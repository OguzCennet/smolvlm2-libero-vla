#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

export PYTHONPATH="$ROOT/src:$ROOT/src/nlu_task${PYTHONPATH:+:$PYTHONPATH}"

DATASET_ROOT="${DATASET_ROOT:-$ROOT/data/libero_goal_image}"
RUN_DIR="${RUN_DIR:-$ROOT/outputs/final_vla}"

if [[ ! -d "$DATASET_ROOT" ]]; then
    echo "ERROR: LIBERO dataset not found: $DATASET_ROOT"
    exit 1
fi

if [[ ! -d "$RUN_DIR" ]]; then
    echo "ERROR: training run not found: $RUN_DIR"
    echo "Run scripts/train.sh first."
    exit 1
fi

python -m correct_target_with_st.evaluate_continuous_errors \
    --run-dir "$RUN_DIR" \
    --dataset-root "$DATASET_ROOT" \
    --validation-manifest "$ROOT/data/splits/validation_episodes.json" \
    --output-dir "$RUN_DIR/continuous_error_analysis" \
    --epochs 1,2,3,4
