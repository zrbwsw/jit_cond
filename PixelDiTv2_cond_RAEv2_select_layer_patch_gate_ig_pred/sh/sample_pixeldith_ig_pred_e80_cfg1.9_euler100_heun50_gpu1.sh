#!/usr/bin/env bash
# 每次评估一个 E80 checkpoint。用 JIT_CFG=1.8 等设置下一档 scale。
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
checkpoint_root="$(dirname -- "$script_dir")/checkpoints"
prefix=stage1-dinov3l-k7-raev2-stage2-pixeldith-0.75-1-ig-pred

usage() {
    echo "用法：JIT_CFG=1.9 bash $0 [--dry-run] [12to19-norepa | all-norepa | all-repa-dinov2b]"
}

variant=""
preview=()
for arg in "$@"; do
    case "$arg" in
        --dry-run) preview=(--dry-run) ;;
        -h|--help) usage; exit 0 ;;
        12to19-norepa|all-norepa|all-repa-dinov2b)
            if [[ -n "$variant" ]]; then
                echo "每次只选择一个 checkpoint。" >&2
                exit 2
            fi
            variant="$arg"
            ;;
        *) usage >&2; exit 2 ;;
    esac
done
variant="${variant:-12to19-norepa}"

export GPU_HOST="${GPU_HOST:-agent-gpu-l2-1}"
export GEN_BSZ="${GEN_BSZ:-16}" EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-16}"
export OFFLINE_GPU_MEMORY_FRACTION="${OFFLINE_GPU_MEMORY_FRACTION:-0.16}"
export STEPS_RAEV2=100 STEPS_PIXEL=50 OFFLINE_FDR6=1
export JIT_CFG="${JIT_CFG:-1.9}" INTERVAL_MIN_PIXEL=0.1 INTERVAL_MAX_PIXEL=1.0
export CFG_BRANCHES_PIXEL="v_1_1 v_0_0"

layer_tag="${variant%%-*}"
repa_tag="${variant#*-}"
export CHECKPOINT="$checkpoint_root/$prefix-$layer_tag-patch-gate-inddrop-$repa_tag-e80/checkpoint-80.pth"
if [[ "$layer_tag" == all ]]; then
    export GROUNDING_LAYERS="0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31"
    export GROUNDING_FINAL=1
else
    export GROUNDING_LAYERS="12 13 14 15 16 17 18 19"
    export GROUNDING_FINAL=0
fi
export REPA_WEIGHT=0
if [[ "$repa_tag" == repa-dinov2b ]]; then
    export REPA_WEIGHT=0.5
fi
printf 'E80 %s | %s | Pixel CFG %s\n' "$variant" "$GPU_HOST" "$JIT_CFG"
exec bash "$script_dir/sample_pixeldith_ig_pred_e80_cfg2.0.sh" "${preview[@]}"
