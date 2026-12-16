#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
GPU_HOST="${GPU_HOST:-agent-gpu-l2-1}"
EXP_NAME="stage1-dinov3l-k7-raev2-stage2-pixeldith-0.75-1-ig-pred-4567-patch-gate-inddrop-e80"
CHECKPOINT="${CHECKPOINT:-$PROJECT_ROOT/checkpoints/$EXP_NAME/checkpoint-80.pth}"
CHECKPOINT_TAG="$(basename "${CHECKPOINT%.pth}")"
JIT_CFG="${JIT_CFG:-2.0}"
INTERVAL_MIN_PIXEL="${INTERVAL_MIN_PIXEL:-0.1}"
INTERVAL_MAX_PIXEL="${INTERVAL_MAX_PIXEL:-1.0}"
read -r -a cfg_branches <<< "${CFG_BRANCHES_PIXEL:-v_1_1 v_0_0}"
read -r -a grounding_layers <<< "${GROUNDING_LAYERS:-4 5 6 7}"
STEPS_PIXEL="${STEPS_PIXEL:-50}"
NUM_IMAGES="${NUM_IMAGES:-50000}"
if [[ "${OFFLINE_FDR6:-0}" == 1 && -n "${IMAGES_DIR:-}" ]]; then
    OUTPUT_DIR="${OUTPUT_DIR:-${IMAGES_DIR%/}/offline_metrics}"
fi
OUTPUT_DIR="${OUTPUT_DIR:-$(dirname "$CHECKPOINT")/eval_${CHECKPOINT_TAG}_jitcfg${JIT_CFG}_${cfg_branches[0]}-${cfg_branches[1]}_interval${INTERVAL_MIN_PIXEL}-${INTERVAL_MAX_PIXEL}_raev2_euler${STEPS_RAEV2:-100}_pixelheun${STEPS_PIXEL}_image${NUM_IMAGES}}"
PYTHON_BIN="${PYTHON_BIN:-/mnt/shared-storage-user/datafactory-share/gushishen/agent-z/envs/irepa-py310-cu126-20261015/bin/python}"
IMAGENET_ROOT="${IMAGENET_ROOT:-/mnt/shared-storage-user/datafactory-share/gushishen/imagenet}"
PRETRAIN_MODELS_ROOT="${PRETRAIN_MODELS_ROOT:-/mnt/shared-storage-user/datafactory-share/gushishen/agent-z/pretrain_models}"
DINO_STAT_PATH="${DINO_STAT_PATH:-/mnt/shared-storage-user/datafactory-share/gushishen/agent-z/RAEv2/stage1/imagenet/dinov3l-k7/stats.pt}"
DINO_ENCODER_WEIGHTS_PATH="${DINO_ENCODER_WEIGHTS_PATH:-$PRETRAIN_MODELS_ROOT/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth}"
REPA_ENCODER_WEIGHTS_PATH="${REPA_ENCODER_WEIGHTS_PATH:-$PRETRAIN_MODELS_ROOT/dinov2_vitb14_pretrain.pth}"
DINOV3_REPO="${DINOV3_REPO:-/mnt/shared-storage-user/datafactory-share/gushishen/agent-z/Pixel_DIffusion/Ours_BaseT_rmsnorm2_Residual_1016/SSL_code/dinov3}"
RAEV2_ROOT="${RAEV2_ROOT:-/mnt/shared-storage-user/datafactory-share/gushishen/agent-z/RAEv2}"
RAEV2_CHECKPOINT="${RAEV2_CHECKPOINT:-$RAEV2_ROOT/stage2/imagenet/dinov3l-k7/checkpoint.pt}"
RAEV2_CONFIG="${RAEV2_CONFIG:-$RAEV2_ROOT/configs/stage2/sampling/imagenet-dinov3l-k7.yaml}"
FID_STATS_ROOT="${FID_STATS_ROOT:-/mnt/shared-storage-user/datafactory-share/gushishen/agent-z/fid_stats}"
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
GEN_BSZ="${GEN_BSZ:-64}"

if [[ $# -gt 1 || ( $# -eq 1 && "${1:-}" != "--dry-run" ) ]]; then
    echo '用法：bash sh/sample_pixeldith_ig_pred_e80_cfg2.0.sh [--dry-run]' >&2
    exit 2
fi
if [[ "${1:-}" != "--dry-run" && "${OFFLINE_FDR6:-0}" != 1 ]]; then
    for path in "$CHECKPOINT" "$DINO_STAT_PATH" "$RAEV2_CHECKPOINT" "$RAEV2_CONFIG"; do
        if [[ ! -f "$path" ]]; then
            echo "Required resource not found: $path" >&2
            exit 1
        fi
    done
fi

args=(
    --checkpoint "$CHECKPOINT" --output_dir "$OUTPUT_DIR"
    --depth 32 --grounding_layers "${grounding_layers[@]}"
    --condition_mode_pixel pred --noise_beta_dino_pixel 0.25
    --steps_pixel "$STEPS_PIXEL"
    --num_images "$NUM_IMAGES" --gen_bsz "$GEN_BSZ"
    --cfg_pixel "$JIT_CFG" --cfg_branches_pixel "${cfg_branches[@]}"
    --interval_min_pixel "$INTERVAL_MIN_PIXEL" --interval_max_pixel "$INTERVAL_MAX_PIXEL"
)
if [[ "${GROUNDING_FINAL:-0}" == 1 ]]; then
    args+=(--grounding_final)
fi
if [[ -n "${REPA_WEIGHT:-}" ]]; then
    args+=(--repa_weight "$REPA_WEIGHT")
fi
if [[ -n "${STEPS_RAEV2:-}" ]]; then
    args+=(--steps_raev2 "$STEPS_RAEV2")
fi
if [[ "${OFFLINE_FDR6:-0}" == 1 ]]; then
    remote=(env IMAGES_DIR="${IMAGES_DIR:-}" EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-64}"
        OFFLINE_GPU_MEMORY_FRACTION="${OFFLINE_GPU_MEMORY_FRACTION:-}"
        NANOGEN_EVALS_ROOT="${NANOGEN_EVALS_ROOT:-$PROJECT_ROOT/../../nanogen-evals}"
        bash sh/offline_sample_eval.sh "$OUTPUT_DIR" "$NUM_IMAGES" "${args[@]}" --samples_only)
else
    printf -v args_string '%q ' "${args[@]}"
    printf -v output_dir_q '%q' "$OUTPUT_DIR"
    printf -v project_root_q '%q' "$PROJECT_ROOT"
    remote=(bash -c "set -o pipefail; mkdir -p $output_dir_q; cd -- $project_root_q && bash sh/sample_pixel.sh $args_string 2>&1 | tee -a $output_dir_q/sampling.log")
fi
ssh_args=()
[[ "${1:-}" != "--dry-run" ]] || ssh_args+=(--dry-run)

export PYTHONPATH="$PROJECT_ROOT:$RAEV2_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
exec "$PROJECT_ROOT/sh/run_on_gpu.sh" "${ssh_args[@]}" "$GPU_HOST" \
    env PYTHON_BIN="$PYTHON_BIN" PYTHONPATH="$PYTHONPATH" \
    PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 \
    NPROC_PER_NODE="$NPROC_PER_NODE" CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES" \
    IMAGENET_ROOT="$IMAGENET_ROOT" PRETRAIN_MODELS_ROOT="$PRETRAIN_MODELS_ROOT" \
    DINO_STAT_PATH="$DINO_STAT_PATH" \
    DINO_ENCODER_WEIGHTS_PATH="$DINO_ENCODER_WEIGHTS_PATH" \
    REPA_ENCODER_WEIGHTS_PATH="$REPA_ENCODER_WEIGHTS_PATH" \
    DINOV3_REPO="$DINOV3_REPO" \
    RAEV2_ROOT="$RAEV2_ROOT" RAEV2_CHECKPOINT="$RAEV2_CHECKPOINT" RAEV2_CONFIG="$RAEV2_CONFIG" \
    FID_STATS_ROOT="$FID_STATS_ROOT" \
    HF_HUB_OFFLINE=1 TORCH_NCCL_TRACE_BUFFER_SIZE=4096 \
    "${remote[@]}"
