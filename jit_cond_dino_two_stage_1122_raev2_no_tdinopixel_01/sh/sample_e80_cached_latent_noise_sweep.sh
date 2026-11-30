#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
project_root="$(cd -- "$script_dir/.." && pwd)"
export EXPERIMENT_DIR="${EXPERIMENT_DIR:-$project_root/checkpoints/stage1-dinov3l-k7-raev2-stage2-jitb-0.75-1-pred-e80}"
export CHECKPOINT="${CHECKPOINT:-$EXPERIMENT_DIR/checkpoint-80.pth}"
export NUM_IMAGES="${NUM_IMAGES:-50000}"
export SEED="${SEED:-0}"
export LATENT_CACHE_DIR="${LATENT_CACHE_DIR:-$EXPERIMENT_DIR/latent_cache/raev2-ddtxl-euler100-image${NUM_IMAGES}-seed${SEED}}"
export CFGS="${CFGS:-2.0}"
if [[ $# -gt 1 || ( $# -eq 1 && "${1:-}" != "--dry-run" ) ]]; then
    echo '用法：bash sh/sample_e80_cached_latent_noise_sweep.sh [--dry-run]' >&2
    exit 2
fi
if [[ "${1:-}" != "--dry-run" && ! -f "$LATENT_CACHE_DIR/manifest.json" ]]; then
    echo "Run sh/cache_raev2_ddt_xl_latents_50k.sh first; manifest not found: $LATENT_CACHE_DIR/manifest.json" >&2
    exit 1
fi
RAEV2_DIR_TAG=raev2-cached-latent-noise-0.75_1 \
    bash "$script_dir/sample_e80_latent_noise_0.75_1_jitcfg2.0.sh" "$@"
RAEV2_DIR_TAG=raev2-cached-latent-noise-0.75 \
    bash "$script_dir/sample_e80_latent_noise_0.75_jitcfg2.0.sh" "$@"
