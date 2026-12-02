#!/usr/bin/env bash
# JiT-B/16 E80: class-conditioned RAEv2 grounding, grounding-only Pixel CFG.
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export GPU_HOST="${GPU_HOST:-agent-gpu-l2-2}"
export MODEL="${MODEL:-JiT-B/16}" EPOCHS="${EPOCHS:-80}"
export GROUNDING_DROP_P="${GROUNDING_DROP_P:-0.1}"
export JIT_CFG="${JIT_CFG:-2.0}"
export EXP_NAME="${EXP_NAME:-stage1-dinov3l-k7-raev2-stage2-jitb-0.75-1-pred-4567-patch-gate-grounding-only-e${EPOCHS}}"
export OUTPUT_DIR="${OUTPUT_DIR:-$root/checkpoints/$EXP_NAME}"
export RESUME="${RESUME:-}"
if [[ "${1:-}" != "--dry-run" && -z "$RESUME" && -e "$OUTPUT_DIR" ]]; then
    echo "Output directory already exists; refusing to overwrite: $OUTPUT_DIR" >&2
    exit 1
fi
export CONDITION_MODE=pred T_DINO_PIXEL=
export T_DINO_PIXEL_LEFT=0.75 T_DINO_PIXEL_RIGHT=1.0
export GROUNDING_LAYERS="${GROUNDING_LAYERS:-4 5 6 7}"
exec bash "$root/sh/train_pixel_raev2.sh" "$@"
