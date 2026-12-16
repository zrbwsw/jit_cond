#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
GPU_HOST="${GPU_HOST:-agent-gpu-l2-2}"
EPOCHS="${EPOCHS:-80}"
DEPTH="${DEPTH:-32}"
LAYER_TAG="${LAYER_TAG:-4567}"
read -r -a grounding_layers <<< "${GROUNDING_LAYERS:-4 5 6 7}"
read -r -a cfg_branches <<< "${CFG_BRANCHES_PIXEL:-v_1_1 v_0_0}"
NOISE_BETA_DINO_PIXEL="${NOISE_BETA_DINO_PIXEL:-0.25}"
REPA_WEIGHT="${REPA_WEIGHT:-0.5}"
REPA_ALIGN_LAYER="${REPA_ALIGN_LAYER:-8}"
LABEL_DROP_PROB="${LABEL_DROP_PROB:-0.1}"
GROUNDING_DROP_P="${GROUNDING_DROP_P:-0.1}"
JIT_CFG="${JIT_CFG:-2.0}"
INTERVAL_MIN_PIXEL="${INTERVAL_MIN_PIXEL:-0.1}"
INTERVAL_MAX_PIXEL="${INTERVAL_MAX_PIXEL:-1.0}"
EXP_NAME="${EXP_NAME:-stage1-dinov3l-k7-raev2-stage2-pixeldith-0.75-1-ig-pred-${LAYER_TAG}-patch-gate-inddrop-e${EPOCHS}}"
OUTPUT_DIR="${OUTPUT_DIR:-$PROJECT_ROOT/checkpoints/$EXP_NAME}"
RESUME="${RESUME:-}"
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
EVAL_FREQ="${EVAL_FREQ:-20}"
SAVE_LAST_FREQ="${SAVE_LAST_FREQ:-1}"
SAVE_INTERVAL="${SAVE_INTERVAL:-20}"
BATCH_SIZE="${BATCH_SIZE:-64}"
ACCUM_STEPS="${ACCUM_STEPS:-2}"

dry_run=0
if [[ "${1:-}" == "--dry-run" ]]; then
    dry_run=1
    shift
fi
if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
    echo '用法：bash sh/stage1_dinov3l_k7_raev2_stage2_pixeldith_0.75_1_ig_pred_4567_patch_gate_inddrop_e80.sh [--dry-run] [额外 main_jit.py 参数]'
    exit 0
fi
if (( ! dry_run )); then
    if [[ -z "$RESUME" && -e "$OUTPUT_DIR" ]]; then
        echo "Output directory already exists; refusing to overwrite: $OUTPUT_DIR" >&2
        exit 1
    fi
    for path in "$DINO_STAT_PATH" "$DINO_ENCODER_WEIGHTS_PATH" "$RAEV2_CHECKPOINT" "$RAEV2_CONFIG"; do
        if [[ ! -f "$path" ]]; then
            echo "Required resource not found: $path" >&2
            exit 1
        fi
    done
    if [[ "$REPA_WEIGHT" != "0" && "$REPA_WEIGHT" != "0.0" && ! -f "$REPA_ENCODER_WEIGHTS_PATH" ]]; then
        echo "REPA teacher weights not found: $REPA_ENCODER_WEIGHTS_PATH" >&2
        exit 1
    fi
    if [[ ! -f "$DINOV3_REPO/hubconf.py" ]]; then
        echo "DINOv3 hubconf.py not found: $DINOV3_REPO" >&2
        exit 1
    fi
    if [[ -n "$RESUME" && ! -f "$RESUME" ]]; then
        echo "Resume checkpoint not found: $RESUME" >&2
        exit 1
    fi
fi

train_args=(
    --output_dir "$OUTPUT_DIR" --epochs "$EPOCHS"
    --depth "$DEPTH" --grounding_layers "${grounding_layers[@]}"
    --condition_mode_pixel pred --noise_beta_dino_pixel "$NOISE_BETA_DINO_PIXEL"
    --repa_weight "$REPA_WEIGHT" --repa_align_layer "$REPA_ALIGN_LAYER"
    --label_drop_prob "$LABEL_DROP_PROB" --grounding_drop_p "$GROUNDING_DROP_P"
    --cfg_pixel "$JIT_CFG" --cfg_branches_pixel "${cfg_branches[@]}"
    --interval_min_pixel "$INTERVAL_MIN_PIXEL" --interval_max_pixel "$INTERVAL_MAX_PIXEL"
    --online_eval --eval_freq "$EVAL_FREQ"
    --save_last_freq "$SAVE_LAST_FREQ" --save_interval "$SAVE_INTERVAL"
    --batch_size "$BATCH_SIZE" --accum_steps "$ACCUM_STEPS"
)
if [[ -n "$RESUME" ]]; then
    train_args+=(--resume "$RESUME")
fi
train_args+=("$@")
printf -v train_args_string '%q ' "${train_args[@]}"
printf -v output_dir_q '%q' "$OUTPUT_DIR"
printf -v project_root_q '%q' "$PROJECT_ROOT"
remote_command="set -o pipefail; mkdir -p $output_dir_q; cd -- $project_root_q && bash sh/train_pixel.sh $train_args_string 2>&1 | tee -a $output_dir_q/train.log"
ssh_args=()
(( ! dry_run )) || ssh_args+=(--dry-run)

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
    bash -c "$remote_command"
