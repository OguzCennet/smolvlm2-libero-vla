#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

export PYTHONPATH="$ROOT/src:$ROOT/src/nlu_task${PYTHONPATH:+:$PYTHONPATH}"

echo "=== Final VLA: NLU ==="
python "$ROOT/src/nlu_task/evaluate_final_vla_nlu_selection_semantic.py"

echo
echo "=== Final VLA: VLU ==="
python "$ROOT/src/nlu_task/evaluate_final_vla_vlu_selection_semantic.py"

if [[ "${RUN_ATTENTION:-0}" == "1" ]]; then
    echo
    echo "=== NLU attention analysis ==="
    python "$ROOT/src/nlu_task/analyze_final_vla_nlu_attention.py"
    python "$ROOT/src/nlu_task/visualize_final_vla_nlu_attention.py"

    echo
    echo "=== VLU attention analysis ==="
    python "$ROOT/src/nlu_task/analyze_final_vla_vlu_attention.py"
    python "$ROOT/src/nlu_task/visualize_final_vla_vlu_attention.py"
fi
