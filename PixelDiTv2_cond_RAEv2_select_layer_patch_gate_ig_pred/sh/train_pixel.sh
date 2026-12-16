#!/usr/bin/env bash
# H200: 8 GPUs × 128 images per GPU = 1024 images per optimizer update.
set -euo pipefail
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source "$PROJECT_ROOT/sh/launch_common.sh"
launch_pixel --model PixelDiT2-H/16 --depth 32 --grounding_layers 4 5 6 7 \
    --condition_mode_pixel pred --epochs 160 --batch_size 128 --accum_steps 1 \
    --lr 2e-4 --warmup_steps 6255 --proj_dropout 0.2 \
    --cfg_pixel 2.0 --interval_min_pixel 0.1 --interval_max_pixel 1.0 \
    --cfg_branches_pixel v_1_1 v_0_0 "$@"
