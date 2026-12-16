#!/usr/bin/env bash
set -euo pipefail
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
experiment="stage1-dinov3l-k7-raev2-stage2-pixeldith-0.75-1-ig-pred-all-patch-gate-inddrop-norepa"
export GPU_HOST=agent-gpu-l2-1 EPOCHS=160
export EXP_NAME="$experiment-e160"
export OUTPUT_DIR="$project_root/checkpoints/$EXP_NAME"

if [[ -f "$OUTPUT_DIR/checkpoint-last.pth" ]]; then
    export RESUME="$OUTPUT_DIR/checkpoint-last.pth"
elif compgen -G "$OUTPUT_DIR/checkpoint-*.pth" > /dev/null; then
    echo "Found E160 checkpoints without checkpoint-last.pth in $OUTPUT_DIR" >&2
    exit 1
else
    export RESUME="$project_root/checkpoints/$experiment-e80/checkpoint-80.pth"
fi
[[ -s "$RESUME" ]] || { echo "Missing or empty resume checkpoint: $RESUME" >&2; exit 1; }
exec bash "$project_root/sh/stage1_dinov3l_k7_raev2_stage2_pixeldith_0.75_1_ig_pred_all_patch_gate_inddrop_norepa_e80.sh" "$@"
