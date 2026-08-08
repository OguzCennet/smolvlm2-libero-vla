#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

export PYTHONPATH="$ROOT/src:$ROOT/src/nlu_task${PYTHONPATH:+:$PYTHONPATH}"

# Headless MuJoCo rendering.
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"

CHECKPOINT="${CHECKPOINT:-$ROOT/checkpoints/final_vla_epoch04}"
DEVICE="${DEVICE:-cuda}"
DTYPE="${DTYPE:-bfloat16}"
N_EPISODES="${N_EPISODES:-5}"
TASK_IDS="${TASK_IDS:-all}"

mkdir -p "$ROOT/outputs/task1"

python "$ROOT/src/utils/evaluate_libero.py" \
    --policy-module correct_target_with_st.libero_policy \
    --policy-factory build_policy \
    --policy-kwargs \
    "{\"checkpoint_dir\":\"$CHECKPOINT\",\"device\":\"$DEVICE\",\"dtype\":\"$DTYPE\"}" \
    --suite libero_goal \
    --img-size 224 \
    --max-steps 300 \
    --settle-steps 10 \
    --n-episodes "$N_EPISODES" \
    --task-ids "$TASK_IDS" \
    --instruction-mode correct \
    --output "$ROOT/outputs/task1/libero_goal_closed_loop.json"
