#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
GPU_HOST="${GPU_HOST:-agent-gpu-l2-2}"
PYTHON_BIN="${PYTHON_BIN:-/mnt/shared-storage-user/datafactory-share/gushishen/agent-z/envs/irepa-py310-cu126-20261015/bin/python}"
IMAGENET_ROOT="${IMAGENET_ROOT:-/mnt/shared-storage-user/datafactory-share/gushishen/imagenet}"
DINO_STAT_PATH="${DINO_STAT_PATH:-$PROJECT_ROOT/../jit_cond_dino_two_stage_1122_raev2/stat/dinov3l_k7_imagenet1k_stats.pt}"
RAEV2_ROOT="${RAEV2_ROOT:-/mnt/shared-storage-user/datafactory-share/gushishen/agent-z/Pixel_DIffusion/RAEv2}"
RAEV2_CHECKPOINT="${RAEV2_CHECKPOINT:-/mnt/shared-storage-user/datafactory-share/gushishen/agent-z/RAEv2/stage2/imagenet/dinov3l-k7/checkpoint.pt}"
RAEV2_CONFIG="${RAEV2_CONFIG:-$RAEV2_ROOT/configs/stage2/sampling/imagenet-dinov3l-k7.yaml}"
EXPERIMENT_DIR="${EXPERIMENT_DIR:-$PROJECT_ROOT/checkpoints/stage1-dinov3l-k7-raev2-stage2-jitb-0.75-1-pred-e80}"
NUM_IMAGES="${NUM_IMAGES:-50000}"
GEN_BSZ="${GEN_BSZ:-256}"
SEED="${SEED:-0}"
LATENT_CACHE_DIR="${LATENT_CACHE_DIR:-$EXPERIMENT_DIR/latent_cache/raev2-ddtxl-euler100-image${NUM_IMAGES}-seed${SEED}}"
CACHE_LOG="${CACHE_LOG:-${LATENT_CACHE_DIR}.log}"
if [[ $# -gt 1 || ( $# -eq 1 && "${1:-}" != "--dry-run" ) ]]; then
    echo '用法：bash sh/cache_raev2_ddt_xl_latents_50k.sh [--dry-run]' >&2
    exit 2
fi
if [[ "${1:-}" != "--dry-run" ]]; then
    for path in "$DINO_STAT_PATH" "$RAEV2_CHECKPOINT" "$RAEV2_CONFIG"; do
        if [[ ! -f "$path" ]]; then
            echo "Required resource not found: $path" >&2
            exit 1
        fi
    done
    if [[ -d "$LATENT_CACHE_DIR" && -n "$(ls -A "$LATENT_CACHE_DIR")" ]]; then
        echo "Latent cache directory must be empty: $LATENT_CACHE_DIR" >&2
        exit 1
    fi
fi

args=(
    --latent_cache_dir "$LATENT_CACHE_DIR"
    --condition_mode_pixel clean
    --dino_stat_path "$DINO_STAT_PATH"
    --raev2_checkpoint "$RAEV2_CHECKPOINT" --raev2_config "$RAEV2_CONFIG"
    --data_path "$IMAGENET_ROOT" --output_dir "$LATENT_CACHE_DIR" --seed "$SEED"
    --gen_bsz "$GEN_BSZ" --num_images "$NUM_IMAGES"
)
printf -v args_string '%q ' "${args[@]}"
printf -v cache_dir_q '%q' "$LATENT_CACHE_DIR"
printf -v cache_log_q '%q' "$CACHE_LOG"
printf -v cache_log_dir_q '%q' "$(dirname "$CACHE_LOG")"
printf -v project_root_q '%q' "$PROJECT_ROOT"
remote_command="set -o pipefail; mkdir -p $cache_dir_q $cache_log_dir_q; cd -- $project_root_q && bash sh/cache_latent.sh $args_string 2>&1 | tee -a $cache_log_q"
ssh_args=()
[[ "${1:-}" != "--dry-run" ]] || ssh_args+=(--dry-run)
export PYTHONPATH="$PROJECT_ROOT:$RAEV2_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
exec "$PROJECT_ROOT/sh/run_on_gpu.sh" "${ssh_args[@]}" "$GPU_HOST" \
    env PYTHON_BIN="$PYTHON_BIN" PYTHONPATH="$PYTHONPATH" \
    PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 \
    CUDA_VISIBLE_DEVICES="0,1,2,3,4,5,6,7" \
    IMAGENET_ROOT="$IMAGENET_ROOT" RAEV2_ROOT="$RAEV2_ROOT" \
    HF_HUB_OFFLINE=1 TORCH_NCCL_TRACE_BUFFER_SIZE=4096 \
    bash -c "$remote_command"
