#!/usr/bin/env bash
# Ground-truth clean-image grounding and independent label/grounding dropout.
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd -- "$script_dir/.." && pwd)"
export GPU_HOST="${GPU_HOST:-agent-gpu-l2-2}"
export MODEL="${MODEL:-JiT-B/16}" EPOCHS="${EPOCHS:-80}"
export CONDITION_MODE=clean
export GROUNDING_SPLIT="${GROUNDING_SPLIT:-val}"
export GROUNDING_LAYERS="${GROUNDING_LAYERS:-4 5 6 7}"
export LABEL_DROP_PROB="${LABEL_DROP_PROB:-0.1}"
export GROUNDING_DROP_P="${GROUNDING_DROP_P:-0.1}"
export JIT_CFG="${JIT_CFG:-2.0}"
export EXP_NAME="${EXP_NAME:-stage1-dinov3l-k7-raev2-stage2-jitb-clean-4567-patch-gate-gd-e${EPOCHS}}"
export OUTPUT_DIR="${OUTPUT_DIR:-$root/checkpoints/$EXP_NAME}"
export RESUME="${RESUME:-}"
if [[ "${1:-}" != "--dry-run" && -z "$RESUME" && -e "$OUTPUT_DIR" ]]; then
    echo "Output directory already exists; refusing to overwrite: $OUTPUT_DIR" >&2
    exit 1
fi
exec bash "$script_dir/train_pixel_raev2.sh" "$@"
