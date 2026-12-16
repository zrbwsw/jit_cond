#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exp_name="stage1-dinov3l-k7-raev2-stage2-pixeldith-0.75-1-ig-pred-12to19-patch-gate-inddrop-norepa-e80"
export CHECKPOINT="$(dirname "$script_dir")/checkpoints/$exp_name/checkpoint-80.pth"
export GPU_HOST=agent-gpu-l2-2
export GROUNDING_LAYERS="12 13 14 15 16 17 18 19"
export STEPS_RAEV2=50
export STEPS_PIXEL=25
export OFFLINE_FDR6=1
exec bash "$script_dir/sample_pixeldith_ig_pred_e80_cfg2.0.sh" "$@"
