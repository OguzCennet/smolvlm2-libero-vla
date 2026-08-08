#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

export PYTHONPATH="$ROOT/src:$ROOT/src/nlu_task${PYTHONPATH:+:$PYTHONPATH}"

DATASET_ROOT="${DATASET_ROOT:-$ROOT/data/libero_goal_image}"

if [[ ! -d "$DATASET_ROOT" ]]; then
    echo "ERROR: LIBERO dataset not found:"
    echo "  $DATASET_ROOT"
    echo
    echo "Set DATASET_ROOT or place libero_goal_image under data/."
    exit 1
fi

python -m correct_target_with_st.train_full \
    --model-id HuggingFaceTB/SmolVLM2-500M-Video-Instruct \
    --dataset-root "$DATASET_ROOT" \
    --train-manifest "$ROOT/data/splits/train_episodes.json" \
    --validation-manifest "$ROOT/data/splits/validation_episodes.json" \
    --action-stats "$ROOT/configs/action_tokenizer_stats.json" \
    --output-dir "$ROOT/outputs/final_vla" \
    --epochs 4 \
    --batch-size 8 \
    --gradient-accumulation-steps 2 \
    --teacher-eval-batch-size 8 \
    --ar-eval-batch-size 4 \
    --lora-learning-rate 2e-4 \
    --action-learning-rate 1e-3 \
    --lora-r 16 \
    --lora-alpha 32 \
    --lora-dropout 0.0 \
    --max-grad-norm 1.0 \
    --num-workers 4 \
    --seed 42 \
    --save-ar-predictions \
    "$@"
