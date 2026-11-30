#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
project_root="$(cd -- "$script_dir/.." && pwd)"
export CHECKPOINT="${CHECKPOINT:-$project_root/checkpoints/stage1-dinov3l-k7-raev2-stage2-jitb-0.75-1-pred-e80/checkpoint-80.pth}"
export CONDITION_MODE=pred
export T_DINO_PIXEL= T_DINO_PIXEL_LEFT=0.75 T_DINO_PIXEL_RIGHT=1.0
export SAMPLE_T_DINO_PIXEL=
export SAMPLE_T_DINO_PIXEL_LEFT=0.75 SAMPLE_T_DINO_PIXEL_RIGHT=1.0
export CFGS="${CFGS:-2.0}"
export RAEV2_DIR_TAG="${RAEV2_DIR_TAG:-raev2-latent-noise-0.75_1}"
exec bash "$script_dir/sample_pixel_raev2_e80_jit_cfgs.sh" "$@"
