#!/usr/bin/env bash
# Distributed offline sampling followed by single-GPU FID, IS, and FDR6 evaluation.
set -euo pipefail
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
REPOSITORY_ROOT="$(dirname -- "$PROJECT_ROOT")"
GPU_HOST="${GPU_HOST:-agent-gpu-l2-1}"
PYTHON_BIN="${PYTHON_BIN:-/mnt/shared-storage-user/datafactory-share/gushishen/agent-z/envs/irepa-py310-cu126-20261015/bin/python}"
IMAGENET_ROOT="${IMAGENET_ROOT:-/mnt/shared-storage-user/datafactory-share/gushishen/imagenet}"
DINO_STAT_PATH="${DINO_STAT_PATH:-$REPOSITORY_ROOT/RAEv2/stage1/imagenet/dinov3l-k7/stats.pt}"
DINO_ENCODER_WEIGHTS_PATH="${DINO_ENCODER_WEIGHTS_PATH:-$REPOSITORY_ROOT/pretrain_models/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth}"
DINO_ENCODER_REPO="${DINO_ENCODER_REPO:-$REPOSITORY_ROOT/Pixel_DIffusion/Ours_BaseT_rmsnorm2_Residual_1016/SSL_code/dinov3}"
RAEV2_ROOT="${RAEV2_ROOT:-$REPOSITORY_ROOT/RAEv2}"
RAEV2_CHECKPOINT="${RAEV2_CHECKPOINT:-$REPOSITORY_ROOT/RAEv2/stage2/imagenet/dinov3l-k7/checkpoint.pt}"
RAEV2_CONFIG="${RAEV2_CONFIG:-$RAEV2_ROOT/configs/stage2/sampling/imagenet-dinov3l-k7.yaml}"
NANOGEN_EVALS_ROOT="${NANOGEN_EVALS_ROOT:-$REPOSITORY_ROOT/nanogen-evals}"
EXP_NAME="${EXP_NAME:-stage1-dinov3l-k7-raev2-stage2-jitb-0.75-1-ig-pred-4567-patch-gate-inddrop-repa-e80}"
CKPT_EPOCH="${CKPT_EPOCH:-80}"
CHECKPOINT="${CHECKPOINT:-$PROJECT_ROOT/checkpoints/$EXP_NAME/checkpoint-$CKPT_EPOCH.pth}"
CONDITION_MODE="${CONDITION_MODE:-pred}"
GROUNDING_SPLIT="${GROUNDING_SPLIT:-}"
GROUNDING_LAYERS="${GROUNDING_LAYERS:-4 5 6 7}"
CFG="${CFG:-2.0}"
CFG_BRANCHES_PIXEL="${CFG_BRANCHES_PIXEL:-v_1_1 v_0_0}"
INTERVAL_MIN="${INTERVAL_MIN:-0.1}"
INTERVAL_MAX="${INTERVAL_MAX:-1.0}"
STEPS_PIXEL="${STEPS_PIXEL:-50}"
NUM_IMAGES="${NUM_IMAGES:-50000}"
GEN_BSZ="${GEN_BSZ:-256}"
SEED="${SEED:-0}"
METRICS="${METRICS:-fid,inception_score,fdr6}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-64}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
IMAGES_DIR="${IMAGES_DIR:-}"
read -r -a cfg_branches <<< "$CFG_BRANCHES_PIXEL"
read -r -a grounding_layers <<< "$GROUNDING_LAYERS"
if [[ ${#cfg_branches[@]} -ne 2 || ${cfg_branches[0]} == "${cfg_branches[1]}" ]]; then
    echo 'CFG_BRANCHES_PIXEL requires two distinct branches, positive then reference' >&2
    exit 2
fi
CKPT_TAG="$(basename "${CHECKPOINT%.pth}")"
if [[ -n "$IMAGES_DIR" ]]; then
    DEFAULT_EVAL_DIR="${IMAGES_DIR%/}/offline_metrics"
else
    GROUNDING_TAG=raev2
    [[ -z "$GROUNDING_SPLIT" ]] || GROUNDING_TAG="groundtruth-$GROUNDING_SPLIT"
    DEFAULT_EVAL_DIR="$(dirname "$CHECKPOINT")/offline_eval_${CKPT_TAG}_jitcfg${CFG}_${cfg_branches[0]}-${cfg_branches[1]}_interval${INTERVAL_MIN}-${INTERVAL_MAX}_${GROUNDING_TAG}_pixelheun${STEPS_PIXEL}_image${NUM_IMAGES}"
fi
EVAL_DIR="${EVAL_DIR:-$DEFAULT_EVAL_DIR}"
if [[ $# -gt 1 || ( $# -eq 1 && "${1:-}" != --dry-run && "${1:-}" != --worker ) ]]; then
    echo 'Usage: bash sh/offline_sample_eval.sh [--dry-run|--worker]' >&2
    exit 2
fi
export PYTHONPATH="$PROJECT_ROOT:$RAEV2_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
remote_env=(
    env PYTHON_BIN="$PYTHON_BIN" PYTHONPATH="$PYTHONPATH"
    PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1
    CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES"
    IMAGENET_ROOT="$IMAGENET_ROOT" DINO_STAT_PATH="$DINO_STAT_PATH"
    DINO_ENCODER_WEIGHTS_PATH="$DINO_ENCODER_WEIGHTS_PATH" DINO_ENCODER_REPO="$DINO_ENCODER_REPO"
    RAEV2_ROOT="$RAEV2_ROOT" RAEV2_CHECKPOINT="$RAEV2_CHECKPOINT" RAEV2_CONFIG="$RAEV2_CONFIG"
    NANOGEN_EVALS_ROOT="$NANOGEN_EVALS_ROOT" CHECKPOINT="$CHECKPOINT"
    CONDITION_MODE="$CONDITION_MODE" GROUNDING_SPLIT="$GROUNDING_SPLIT"
    GROUNDING_LAYERS="$GROUNDING_LAYERS" CFG="$CFG" CFG_BRANCHES_PIXEL="$CFG_BRANCHES_PIXEL"
    INTERVAL_MIN="$INTERVAL_MIN" INTERVAL_MAX="$INTERVAL_MAX" STEPS_PIXEL="$STEPS_PIXEL"
    NUM_IMAGES="$NUM_IMAGES" GEN_BSZ="$GEN_BSZ" SEED="$SEED"
    METRICS="$METRICS" EVAL_BATCH_SIZE="$EVAL_BATCH_SIZE"
    IMAGES_DIR="$IMAGES_DIR" EVAL_DIR="$EVAL_DIR"
)
if [[ "${1:-}" == --dry-run ]]; then
    bash "$PROJECT_ROOT/sh/run_on_gpu.sh" --dry-run "$GPU_HOST" \
        "${remote_env[@]}" bash "$PROJECT_ROOT/sh/offline_sample_eval.sh" --worker
    exit 0
fi
if [[ "${1:-}" != --worker ]]; then
    exec bash "$PROJECT_ROOT/sh/run_on_gpu.sh" "$GPU_HOST" \
        "${remote_env[@]}" bash "$PROJECT_ROOT/sh/offline_sample_eval.sh" --worker
fi

if [[ -f "$EVAL_DIR/offline_metrics.json" ]]; then
    echo "Offline evaluation already complete: $EVAL_DIR/offline_metrics.json"
    cat "$EVAL_DIR/offline_metrics.json"
    exit 0
fi
if [[ -n "$IMAGES_DIR" ]]; then
    [[ -d "$IMAGES_DIR" ]] || { echo "Image directory not found: $IMAGES_DIR" >&2; exit 1; }
else
    resources=("$CHECKPOINT" "$DINO_STAT_PATH" "$DINO_ENCODER_WEIGHTS_PATH")
    if [[ -z "$GROUNDING_SPLIT" ]]; then
        resources+=("$RAEV2_CHECKPOINT" "$RAEV2_CONFIG")
    fi
    for path in "${resources[@]}"; do
        [[ -f "$path" ]] || { echo "Required resource not found: $path" >&2; exit 1; }
    done
    [[ -f "$DINO_ENCODER_REPO/hubconf.py" ]] || { echo "DINOv3 hubconf.py not found: $DINO_ENCODER_REPO" >&2; exit 1; }
fi
mkdir -p "$EVAL_DIR"
exec 9>"$EVAL_DIR/.offline_eval.lock"
flock -n 9 || { echo "Another offline evaluation is running: $EVAL_DIR" >&2; exit 1; }
exec > >(tee -a "$EVAL_DIR/launcher.log") 2>&1

assets_tmp="$EVAL_DIR/evaluation_assets.json.incomplete"
"$PYTHON_BIN" -m evaluation.evaluate_fdr6 --check-assets \
    --cache-root "$NANOGEN_EVALS_ROOT" --metrics "$METRICS" > "$assets_tmp"
mv "$assets_tmp" "$EVAL_DIR/evaluation_assets.json"

image_dir="$IMAGES_DIR"
if [[ -z "$image_dir" ]]; then
    if [[ ! -f "$EVAL_DIR/image_dir.txt" ]]; then
        args=(
            --checkpoint "$CHECKPOINT" --condition_mode_pixel "$CONDITION_MODE"
            --grounding_layers "${grounding_layers[@]}"
            --dino_stat_path "$DINO_STAT_PATH"
            --dino_encoder_weights_path "$DINO_ENCODER_WEIGHTS_PATH"
            --dino_encoder_repo "$DINO_ENCODER_REPO"
            --data_path "$IMAGENET_ROOT" --output_dir "$EVAL_DIR" --seed "$SEED"
            --steps_pixel "$STEPS_PIXEL" --sampling_method_pixel heun
            --cfg_pixel "$CFG" --cfg_branches_pixel "${cfg_branches[@]}"
            --interval_min_pixel "$INTERVAL_MIN" --interval_max_pixel "$INTERVAL_MAX"
            --gen_bsz "$GEN_BSZ" --num_images "$NUM_IMAGES"
        )
        if [[ -z "$GROUNDING_SPLIT" ]]; then
            args+=(--raev2_checkpoint "$RAEV2_CHECKPOINT" --raev2_config "$RAEV2_CONFIG")
        else
            args+=(--grounding_split "$GROUNDING_SPLIT")
        fi
        IFS=, read -r -a gpus <<< "$CUDA_VISIBLE_DEVICES"
        "$PYTHON_BIN" -m torch.distributed.run --standalone --nnodes=1 \
            --nproc_per_node="${#gpus[@]}" offline_sample.py "${args[@]}" \
            2>&1 | tee -a "$EVAL_DIR/sampling.log"
    fi
    [[ -f "$EVAL_DIR/image_dir.txt" ]] || { echo "Sampling did not publish image_dir.txt" >&2; exit 1; }
    IFS= read -r image_dir < "$EVAL_DIR/image_dir.txt"
fi
IFS=, read -r -a gpus <<< "$CUDA_VISIBLE_DEVICES"
CUDA_VISIBLE_DEVICES="${gpus[0]}" "$PYTHON_BIN" -m evaluation.evaluate_fdr6 \
    --images "$image_dir" --expected-count "$NUM_IMAGES" \
    --metrics "$METRICS" --cache-root "$NANOGEN_EVALS_ROOT" \
    --device cuda --batch-size "$EVAL_BATCH_SIZE" \
    --output-json "$EVAL_DIR/offline_metrics.json" \
    2>&1 | tee -a "$EVAL_DIR/offline_metrics.log"
