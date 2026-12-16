#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
checkpoint_root="$script_dir/../checkpoints"
experiment="stage1-dinov3l-k7-raev2-stage2-pixeldith-0.75-1-ig-pred-12to19-patch-gate-inddrop-norepa"
export GPU_HOST=agent-gpu-l2-1 EPOCHS=160
export EXP_NAME="$experiment-e160"
export OUTPUT_DIR="$checkpoint_root/$EXP_NAME"

if [[ -s "$OUTPUT_DIR/checkpoint-last.pth" ]]; then
    export RESUME="$OUTPUT_DIR/checkpoint-last.pth"
elif [[ -e "$OUTPUT_DIR" ]]; then
    echo "E160 output already exists without checkpoint-last.pth: $OUTPUT_DIR" >&2
    exit 1
else
    export RESUME="$checkpoint_root/$experiment-e80/checkpoint-80.pth"
fi
[[ -s "$RESUME" ]] || { echo "Missing resume checkpoint: $RESUME" >&2; exit 1; }
exec bash "$script_dir/stage1_dinov3l_k7_raev2_stage2_pixeldith_0.75_1_ig_pred_12to19_patch_gate_inddrop_norepa_e80.sh" "$@"
