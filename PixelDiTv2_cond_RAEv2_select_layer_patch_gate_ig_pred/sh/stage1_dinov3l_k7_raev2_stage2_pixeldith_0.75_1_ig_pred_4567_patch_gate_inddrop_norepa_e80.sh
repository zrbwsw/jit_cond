#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd -- "$script_dir/.." && pwd)"
export EPOCHS="${EPOCHS:-80}"
export REPA_WEIGHT=0
export EXP_NAME="${EXP_NAME:-stage1-dinov3l-k7-raev2-stage2-pixeldith-0.75-1-ig-pred-4567-patch-gate-inddrop-norepa-e${EPOCHS}}"
export OUTPUT_DIR="${OUTPUT_DIR:-$root/checkpoints/$EXP_NAME}"
export RESUME="${RESUME:-}"
exec bash "$script_dir/stage1_dinov3l_k7_raev2_stage2_pixeldith_0.75_1_ig_pred_4567_patch_gate_inddrop_e80.sh" "$@"
