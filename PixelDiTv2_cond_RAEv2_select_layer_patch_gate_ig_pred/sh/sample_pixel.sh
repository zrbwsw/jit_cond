#!/usr/bin/env bash
# Sample RAEv2 semantics and draw RGB with the Pixel EMA. Trailing CLI flags override defaults.
set -euo pipefail
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source "$PROJECT_ROOT/sh/launch_common.sh"
launch_pixel --evaluate_gen \
    --checkpoint "${PIXEL_CHECKPOINT:-$PROJECT_ROOT/checkpoints/stage1-dinov3l-k7-raev2-stage2-pixeldith-0.75-1-ig-pred-4567-patch-gate-inddrop-e80/checkpoint-last.pth}" \
    --depth 32 --grounding_layers 4 5 6 7 --condition_mode_pixel pred \
    --steps_pixel 50 --cfg_pixel 2.0 --interval_min_pixel 0.1 --interval_max_pixel 1.0 \
    --cfg_branches_pixel v_1_1 v_0_0 "$@"
