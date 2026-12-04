#!/usr/bin/env bash
# Run directly on one H200 node. Code, model assets and training outputs may live on separate mounts.
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
mode="${1:-help}"
if (( $# )); then shift; fi
share="${SHARED_ROOT:-/mnt/shared-storage-user/datafactory-share/gushishen}"
python_bin="${PYTHON_BIN:-python}"
first_dir() {
    local dir
    for dir in "$@"; do if [[ -d "$dir" ]]; then printf '%s\n' "$dir"; return; fi; done
    printf '%s\n' "$1"
}
export RAEV2_ROOT="${RAEV2_ROOT:-$root/../RAEv2}"
assets="${RAEV2_MODELS_ROOT:-$(first_dir "$RAEV2_ROOT/pretrained_models" "$share/agent-z/RAEv2" /data0/datasets/raev2-models-k7 "$RAEV2_ROOT")}"
cache="${NANOGEN_EVALS_ROOT:-$(first_dir "$share/agent-z/nanogen-evals" "$share/agent-z/Pixel_DIffusion/nanogen-evals" "$share/agent-z/Pixel_Diffusion/nanogen-evals" "$root/../../Pixel_Diffusion/nanogen-evals" "$root/../nanogen-evals")}"
export HF_HOME="${HF_HOME:-$cache/huggingface}" TORCH_HOME="${TORCH_HOME:-$cache/torch}"
inception_file="weights-inception-2015-12-05-6726825d.pth"
fid_stats="${FID_STATS_ROOT:-$root/../../Pixel_Diffusion/fid_stats}"
if [[ -z "${FD_INCEPTION_WEIGHTS:-}" && ! -f "$TORCH_HOME/hub/checkpoints/$inception_file" && -f "$fid_stats/$inception_file" ]]; then
    export FD_INCEPTION_WEIGHTS="$fid_stats/$inception_file"
fi
stats="${FD_STATS_DIR:-$cache/stats}"
snap="$stats/datasets--nanovisionx--nanogen-evals-stats"
if [[ -f "$snap/refs/main" ]]; then stats="$snap/snapshots/$(cat "$snap/refs/main")"; fi
ddt="${DDT_CHECKPOINT:-$assets/stage2/imagenet/dinov3l-k7/checkpoint.pt}"
out="${OUTPUT_DIR:-$root/outputs/image_fd_sim}"
decoder="${RAE_DECODER:-$assets/stage1/imagenet/dinov3l-k7/decoder.pt}"
norm="${RAE_NORM_STATS:-$assets/stage1/imagenet/dinov3l-k7/stats.pt}"
args=()
case "$mode" in
  check) exec "$python_bin" "$root/train_fd.py" check --stats-dir "$stats" "$@" ;;
  baselines) exec "$python_bin" "$root/train_fd.py" baselines --weights "$ddt" --decoder "$decoder" \
      --norm-stats "$norm" --output "$out" "$@" ;;
  train)
    args=(--stats-dir "$stats" --decoder "$decoder" --norm-stats "$norm" --output "$out")
    if [[ -n "${RESUME:-}" ]]; then args+=(--resume "$RESUME"); else args+=(--weights "$ddt"); fi ;;
  fresh) args=(--weights "${CHECKPOINT:-$ddt}" --stats-dir "$stats" --decoder "$decoder" --norm-stats "$norm") ;;
  sample) args=(--weights "${CHECKPOINT:-$ddt}" --decoder "$decoder" --norm-stats "$norm" --output "${SAMPLE_DIR:-$out/images}") ;;
  latent) args=(--weights "${CHECKPOINT:-$ddt}" --output "${SAMPLE_DIR:-$out/latents}") ;;
  metrics)
    evaluator="$root/../jit_cond_dino_two_stage_1122_raev2_no_tdinopixel_01_select_layer_patch_gate_gd"
    export PYTHONPATH="$evaluator${PYTHONPATH:+:$PYTHONPATH}"
    exec "$python_bin" -m evaluation.evaluate_fdr6 --images "${SAMPLE_DIR:-$out/images}" \
        --cache-root "$cache" --expected-count "${COUNT:-50000}" --output-json "$out/image-metrics.json" "$@" ;;
  *) echo "Usage: bash run.sh {check|train|fresh|sample|latent|metrics|baselines} [options]"; exit 2 ;;
esac
dist_args=(--standalone)
if (( ${NNODES:-1} > 1 )); then
    dist_args=(--nnodes="$NNODES" --node_rank="${NODE_RANK:?set NODE_RANK on each node}"
        --master_addr="${MASTER_ADDR:?set MASTER_ADDR to the first node}" --master_port="${MASTER_PORT:-29500}")
fi
exec "$python_bin" -m torch.distributed.run "${dist_args[@]}" --nproc_per_node="${NPROC_PER_NODE:-8}" \
    "$root/train_fd.py" "$mode" "${args[@]}" "$@"
