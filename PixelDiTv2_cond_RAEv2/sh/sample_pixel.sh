#!/usr/bin/env bash
# Sample RAEv2 semantics and draw RGB with the Pixel EMA. Trailing CLI flags override defaults.
set -euo pipefail
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source "$PROJECT_ROOT/sh/launch_common.sh"
launch_pixel --evaluate_gen \
    --checkpoint "${PIXEL_CHECKPOINT:-$PROJECT_ROOT/checkpoints/stage1-dinov3l-k7-raev2-stage2-pixeldith-e80/checkpoint-last.pth}" \
    --steps_pixel 50 --cfg_pixel 2.4 --interval_min_pixel 0.125 --interval_max_pixel 0.9 "$@"
