#!/usr/bin/env bash
set -euo pipefail
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export GPU_HOST=agent-gpu-l2-1 EPOCHS=160
export EXP_NAME=stage1-dinov3l-k7-raev2-stage2-pixeldith-0.75-1-ig-pred-12to19-patch-gate-inddrop-norepa-e160
export OUTPUT_DIR="$project_root/checkpoints/$EXP_NAME"
export RESUME="$OUTPUT_DIR/checkpoint-last.pth"
exec bash "$project_root/sh/stage1_dinov3l_k7_raev2_stage2_pixeldith_0.75_1_ig_pred_12to19_patch_gate_inddrop_norepa_e80.sh" "$@"
