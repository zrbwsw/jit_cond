#!/usr/bin/env bash
set -euo pipefail

# Same Table 7 pred recipe, with the clean-latent weight sampled from U[0.5, 1).
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export T_DINO_PIXEL_LEFT=0.5
export T_DINO_PIXEL_RIGHT=1.0
export EXP_NAME="${EXP_NAME:-stage1-dinov3l-k7-raev2-stage2-jitb-0.5-1-pred-e${EPOCHS:-80}}"
exec bash "$script_dir/stage1_dinov3l_k7_raev2_stage2_jitb_0.75_1_pred_e80.sh" "$@"
