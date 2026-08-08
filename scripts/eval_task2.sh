#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

export PYTHONPATH="$ROOT/src:$ROOT/src/nlu_task${PYTHONPATH:+:$PYTHONPATH}"

DATASET_ROOT="${DATASET_ROOT:-$ROOT/data/libero_goal_image}"

if [[ ! -d "$DATASET_ROOT" ]]; then
    echo "ERROR: LIBERO dataset not found: $DATASET_ROOT"
    exit 1
fi

python -m correct_target_with_st.evaluate_instruction_i1_i2_i6
