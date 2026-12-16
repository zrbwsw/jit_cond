#!/usr/bin/env bash
set -euo pipefail
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export GPU_HOST=agent-gpu-l2-2 EPOCHS=80
export DEPTH=32 GROUNDING_LAYERS="4 5 6 7" REPA_WEIGHT=0.5 REPA_ALIGN_LAYER=8
export EXP_NAME=stage1-dinov3l-k7-raev2-stage2-pixeldith-0.75-1-ig-pred-4567-patch-gate-inddrop-e80
export OUTPUT_DIR="$project_root/checkpoints/$EXP_NAME"
export RESUME="$OUTPUT_DIR/checkpoint-20.pth"
# Subsequent invocations resume from the last completed epoch of this run.
if [[ -f "$OUTPUT_DIR/checkpoint-last.pth" ]]; then
    export RESUME="$OUTPUT_DIR/checkpoint-last.pth"
fi
exec bash "$project_root/sh/stage1_dinov3l_k7_raev2_stage2_pixeldith_0.75_1_ig_pred_4567_patch_gate_inddrop_e80.sh" "$@"
