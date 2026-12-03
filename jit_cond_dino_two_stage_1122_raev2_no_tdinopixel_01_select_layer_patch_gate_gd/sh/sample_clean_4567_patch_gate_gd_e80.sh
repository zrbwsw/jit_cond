#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
GPU_HOST="${GPU_HOST:-agent-gpu-l2-2}"
PYTHON_BIN="${PYTHON_BIN:-/mnt/shared-storage-user/datafactory-share/gushishen/agent-z/envs/irepa-py310-cu126-20261015/bin/python}"
IMAGENET_ROOT="${IMAGENET_ROOT:-/mnt/shared-storage-user/datafactory-share/gushishen/imagenet}"
DINO_STAT_PATH="${DINO_STAT_PATH:-$PROJECT_ROOT/../RAEv2/stage1/imagenet/dinov3l-k7/stats.pt}"
DINO_ENCODER_WEIGHTS_PATH="${DINO_ENCODER_WEIGHTS_PATH:-/mnt/shared-storage-user/datafactory-share/gushishen/agent-z/pretrain_models/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth}"
DINO_ENCODER_REPO="${DINO_ENCODER_REPO:-/mnt/shared-storage-user/datafactory-share/gushishen/agent-z/Pixel_DIffusion/Ours_BaseT_rmsnorm2_Residual_1016/SSL_code/dinov3}"
RAEV2_ROOT="${RAEV2_ROOT:-$PROJECT_ROOT/../RAEv2}"
CHECKPOINT="${CHECKPOINT:-$PROJECT_ROOT/checkpoints/stage1-dinov3l-k7-raev2-stage2-jitb-clean-4567-patch-gate-gd-e80/checkpoint-80.pth}"
CHECKPOINT_TAG="$(basename "${CHECKPOINT%.pth}")"
NUM_IMAGES="${NUM_IMAGES:-50000}"
GEN_BSZ="${GEN_BSZ:-256}"
STEPS_PIXEL="${STEPS_PIXEL:-50}"
SEED="${SEED:-0}"
read -r -a cfgs <<< "${CFGS:-2.0}"
read -r -a cfg_branches <<< "${CFG_BRANCHES_PIXEL:-v_1_1 v_0_0}"
if [[ ${#cfg_branches[@]} -ne 2 || ! ${cfg_branches[0]} =~ ^v_[01]_[01]$ ||
      ! ${cfg_branches[1]} =~ ^v_[01]_[01]$ || ${cfg_branches[0]} == "${cfg_branches[1]}" ]]; then
    echo 'CFG_BRANCHES_PIXEL requires two distinct v_y_g branches, positive then reference' >&2
    exit 2
fi
if [[ $# -gt 1 || ( $# -eq 1 && "${1:-}" != --dry-run ) ]]; then
    echo '用法：CHECKPOINT=/abs/checkpoint-80.pth CFGS="2.0" bash sh/sample_clean_4567_patch_gate_gd_e80.sh [--dry-run]' >&2
    exit 2
fi
if [[ "${1:-}" != --dry-run ]]; then
    for path in "$CHECKPOINT" "$DINO_STAT_PATH" "$DINO_ENCODER_WEIGHTS_PATH"; do
        if [[ ! -f "$path" ]]; then
            echo "Required resource not found: $path" >&2
            exit 1
        fi
    done
    if [[ ! -f "$DINO_ENCODER_REPO/hubconf.py" ]]; then
        echo "DINOv3 hubconf.py not found: $DINO_ENCODER_REPO" >&2
        exit 1
    fi
fi

export PYTHONPATH="$PROJECT_ROOT:$RAEV2_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
for cfg in "${cfgs[@]}"; do
    read -r -a grounding_layers <<< "${GROUNDING_LAYERS:-4 5 6 7}"
    eval_dir="$(dirname "$CHECKPOINT")/eval_${CHECKPOINT_TAG}_jitcfg${cfg}_${cfg_branches[0]}-${cfg_branches[1]}_groundtruth-clean_pixelheun${STEPS_PIXEL}_image${NUM_IMAGES}"
    args=(
        --checkpoint "$CHECKPOINT" --grounding_layers "${grounding_layers[@]}"
        --condition_mode_pixel clean
        --dino_stat_path "$DINO_STAT_PATH"
        --dino_encoder_weights_path "$DINO_ENCODER_WEIGHTS_PATH"
        --dino_encoder_repo "$DINO_ENCODER_REPO"
        --data_path "$IMAGENET_ROOT" --output_dir "$eval_dir" --seed "$SEED"
        --grounding_split "${GROUNDING_SPLIT:-val}"
        --steps_pixel "$STEPS_PIXEL" --sampling_method_pixel heun
        --cfg_pixel "$cfg" --cfg_branches_pixel "${cfg_branches[@]}"
        --interval_min_pixel 0.1 --interval_max_pixel 1.0
        --gen_bsz "$GEN_BSZ" --num_images "$NUM_IMAGES"
    )
    printf -v args_string '%q ' "${args[@]}"
    printf -v eval_dir_q '%q' "$eval_dir"
    printf -v project_root_q '%q' "$PROJECT_ROOT"
    remote_command="set -o pipefail; mkdir -p $eval_dir_q; cd -- $project_root_q && bash sh/sample_grounding_upperbound.sh $args_string 2>&1 | tee -a $eval_dir_q/sampling.log"
    ssh_args=()
    [[ "${1:-}" != --dry-run ]] || ssh_args+=(--dry-run)
    "$PROJECT_ROOT/sh/run_on_gpu.sh" "${ssh_args[@]}" "$GPU_HOST" \
        env PYTHON_BIN="$PYTHON_BIN" PYTHONPATH="$PYTHONPATH" \
        PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 \
        CUDA_VISIBLE_DEVICES="0,1,2,3,4,5,6,7" \
        IMAGENET_ROOT="$IMAGENET_ROOT" RAEV2_ROOT="$RAEV2_ROOT" \
        PRETRAIN_MODELS_ROOT="${PRETRAIN_MODELS_ROOT:-/mnt/shared-storage-user/datafactory-share/gushishen/agent-z/pretrain_models}" \
        FID_STATS_ROOT="${FID_STATS_ROOT:-/mnt/shared-storage-user/datafactory-share/gushishen/agent-z/fid_stats}" \
        DINOV3_REPO="$DINO_ENCODER_REPO" \
        HF_HUB_OFFLINE=1 TORCH_NCCL_TRACE_BUFFER_SIZE=4096 \
        bash -c "$remote_command"
done
