#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export DEPTH=32
export GROUNDING_LAYERS="0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31"
export REPA_WEIGHT=0.5 REPA_ALIGN_LAYER=8
export EXP_NAME="${EXP_NAME:-stage1-dinov3l-k7-raev2-stage2-pixeldith-0.75-1-ig-pred-all-patch-gate-inddrop-repa-dinov2b-e${EPOCHS:-80}}"
exec bash "$script_dir/stage1_dinov3l_k7_raev2_stage2_pixeldith_0.75_1_ig_pred_4567_patch_gate_inddrop_e80.sh" "$@" --grounding_final
