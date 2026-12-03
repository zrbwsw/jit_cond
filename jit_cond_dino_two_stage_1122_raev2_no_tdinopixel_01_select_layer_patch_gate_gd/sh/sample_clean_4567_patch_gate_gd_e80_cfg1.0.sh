#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd -- "$script_dir/.." && pwd)"
export CHECKPOINT="${CHECKPOINT:-$root/checkpoints/stage1-dinov3l-k7-raev2-stage2-jitb-clean-4567-patch-gate-gd-e80/checkpoint-80.pth}"
export CFGS=1.0
export CFG_BRANCHES_PIXEL="${CFG_BRANCHES_PIXEL:-v_1_1 v_0_0}"
export GROUNDING_SPLIT="${GROUNDING_SPLIT:-val}"
exec bash "$script_dir/sample_clean_4567_patch_gate_gd_e80.sh" "$@"
