#!/usr/bin/env bash
# JiT-B/16 with independent conditioning dropout and pooled-patch gates on the selected blocks.
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export GPU_HOST="${GPU_HOST:-agent-gpu-l2-2}"
export MODEL="${MODEL:-JiT-B/16}" EPOCHS="${EPOCHS:-80}"
export CONDITION_MODE=pred T_DINO_PIXEL=
export T_DINO_PIXEL_LEFT=0.75 T_DINO_PIXEL_RIGHT=1.0
export GROUNDING_LAYERS="${GROUNDING_LAYERS:-4 5 6 7}"
exec bash "$root/sh/train_pixel_raev2.sh" "$@"
