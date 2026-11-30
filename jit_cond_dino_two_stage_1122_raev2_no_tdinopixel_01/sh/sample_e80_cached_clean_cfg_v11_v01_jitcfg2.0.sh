#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
project_root="$(cd -- "$script_dir/.." && pwd)"
experiment_dir="${EXPERIMENT_DIR:-$project_root/checkpoints/stage1-dinov3l-k7-raev2-stage2-jitb-0.75-1-pred-e80}"
export CHECKPOINT="${CHECKPOINT:-$experiment_dir/checkpoint-80.pth}"
export CONDITION_MODE=pred
export T_DINO_PIXEL= T_DINO_PIXEL_LEFT=0.75 T_DINO_PIXEL_RIGHT=1.0
export SAMPLE_T_DINO_PIXEL= SAMPLE_T_DINO_PIXEL_LEFT= SAMPLE_T_DINO_PIXEL_RIGHT=
export LATENT_CACHE_DIR="${LATENT_CACHE_DIR:-$experiment_dir/latent_cache/raev2-ddtxl-euler100-image50000-seed0}"
export CFG_BRANCHES_PIXEL="${CFG_BRANCHES_PIXEL:-v_1_1 v_0_1}"
export CFGS="${CFGS:-2.0}"
export RAEV2_DIR_TAG="${RAEV2_DIR_TAG:-raev2-cfg-v11-v01-clean}"
exec bash "$script_dir/sample_pixel_raev2_e80_jit_cfgs.sh" "$@"
