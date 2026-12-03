#!/usr/bin/env bash
# Table 14 IG-pred with DINOv2-B/14 REPA at block 8 (one-based).
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd -- "$script_dir/.." && pwd)"
export LABEL_DROP_PROB="${LABEL_DROP_PROB:-0.1}"
export GROUNDING_DROP_P="${GROUNDING_DROP_P:-0.1}"
export GROUNDING_LAYERS="${GROUNDING_LAYERS:-4 5 6 7}"
export EPOCHS="${EPOCHS:-80}"
export JIT_CFG="${JIT_CFG:-2.0}"
export GPU_HOST="${GPU_HOST:-agent-gpu-l2-1}"
export MODEL="${MODEL:-JiT-B/16}"
export REPA_WEIGHT="${REPA_WEIGHT:-0.5}" REPA_ALIGN_LAYER="${REPA_ALIGN_LAYER:-8}"
export CONDITION_MODE=pred T_DINO_PIXEL=
export T_DINO_PIXEL_LEFT=0.75 T_DINO_PIXEL_RIGHT=1.0
export EXP_NAME="${EXP_NAME:-stage1-dinov3l-k7-raev2-stage2-jitb-0.75-1-ig-pred-4567-patch-gate-inddrop-repa-e${EPOCHS}}"
export OUTPUT_DIR="${OUTPUT_DIR:-$root/checkpoints/$EXP_NAME}"
export RESUME="${RESUME:-}"
if [[ "${1:-}" != "--dry-run" && -z "$RESUME" && -e "$OUTPUT_DIR" ]]; then
    echo "Output directory already exists; refusing to overwrite: $OUTPUT_DIR" >&2
    exit 1
fi
exec bash "$script_dir/train_pixel_raev2.sh" "$@"
