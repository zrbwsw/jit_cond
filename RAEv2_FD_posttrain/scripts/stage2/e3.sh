#!/usr/bin/env bash
# Run on the H200 node. Every asset path can be overridden.
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$root"
mode="${1:-help}"
if [[ $# -gt 0 ]]; then shift; fi
share="${SHARED_ROOT:-/mnt/shared-storage-user/datafactory-share/gushishen}"
rae="${RAEV2_MODELS_ROOT:-$share/agent-z/RAEv2}"
model_file() {
    local relative="$1" base
    for base in "${RAEV2_MODELS_ROOT:-}" "$root/pretrained_models" "$rae" "$root/../RAEv2" "$root/../RAEv2/pretrained_models"; do
        if [[ -n "$base" && -f "$base/$relative" ]]; then
            printf '%s\n' "$base/$relative"
            return
        fi
    done
    printf '%s\n' "$rae/$relative"
}
norm="${DINO_STAT_PATH:-$(model_file stage1/imagenet/dinov3l-k7/stats.pt)}"
export DINOV3_REPO_DIR="${DINOV3_REPO_DIR:-${DINO_ENCODER_REPO:-$share/agent-z/Pixel_DIffusion/Ours_BaseT_rmsnorm2_Residual_1016/SSL_code/dinov3}}"
export DINOV3_CKPT_DIR="${DINOV3_CKPT_DIR:-${PRETRAIN_MODELS_ROOT:-$share/agent-z/pretrain_models}}"
export PYTHONPATH="$root/src${PYTHONPATH:+:$PYTHONPATH}"
python_bin="${PYTHON_BIN:-python}"
reference="${FD_REFERENCE:-results/latent_fd_stats}"
out="${OUTPUT_DIR:-results/e3}"
case "$mode" in
  inspect) exec "$python_bin" src/train_fd.py inspect "$norm" "$@" ;;
  reference) args=(--reference "$reference" --norm-stats "$norm" --data "${IMAGENET_ROOT:-$share/imagenet}") ;;
  train)
    args=(--reference "$reference" --output "$out")
    if [[ -n "${RESUME:-}" ]]; then args+=(--resume "$RESUME")
    else args+=(--pretrained "${RAEV2_CHECKPOINT:-$(model_file stage2/imagenet/dinov3l-k7/checkpoint.pt)}"); fi ;;
  eval) args=(--reference "$reference" --checkpoint "${CHECKPOINT:-$out/generator.pt}") ;;
  sample) args=(--output "${SAMPLE_DIR:-results/e3_samples}" --checkpoint "${CHECKPOINT:-$out/generator.pt}") ;;
  *) echo "Usage: bash scripts/stage2/e3.sh {inspect|reference|train|eval|sample} [options]"; exit 2 ;;
esac
exec "$python_bin" -m torch.distributed.run --standalone --nproc_per_node="${NPROC_PER_NODE:-8}" \
    src/train_fd.py "$mode" "${args[@]}" "$@"
