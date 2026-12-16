#!/usr/bin/env bash
# Resume the interrupted 8 x 16 E80 sweep point. No process is stopped here.
set -euo pipefail
project="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
root="$(dirname -- "$(dirname -- "$project")")"
entry="$project/sh/${BASH_SOURCE[0]##*/}"
host=agent-gpu-l2-1
session=gpu1-pixeldith-e80-12to19-cfg15-resume
exp=stage1-dinov3l-k7-raev2-stage2-pixeldith-0.75-1-ig-pred-12to19-patch-gate-inddrop-norepa-e80
ck="$project/checkpoints/$exp"
out="$ck/eval_checkpoint-80_jitcfg1.5_v_1_1-v_0_0_interval0.1-1.0_raev2_euler100_pixelheun50_image50000"
images="$out/epoch80-cfg1.5-8ogno_na"
py="$root/envs/irepa-py310-cu126-20261015/bin/python"
args=(--checkpoint "$ck/checkpoint-80.pth" --output_dir "$out" --resume_samples "$images"
      --depth 32 --grounding_layers 12 13 14 15 16 17 18 19 --repa_weight 0
      --condition_mode_pixel pred --noise_beta_dino_pixel 0.25 --steps_raev2 100 --steps_pixel 50
      --cfg_pixel 1.5 --cfg_branches_pixel v_1_1 v_0_0 --interval_min_pixel 0.1 --interval_max_pixel 1.0
      --num_images 50000 --gen_bsz 16 --seed 0 --samples_only)
worker=(bash "$project/sh/offline_sample_eval.sh" "$out" 50000 "${args[@]}")
here=$(hostname -s)
printf 'Host %s, cwd %s\n' "$here" "$PWD"
if [[ $# == 1 && $1 == --dry-run ]]; then
    printf 'GPU1, 8 x 16, tmux %s\n' "$session"
    printf '%q ' "${worker[@]}"; printf '\n'
    exit 0
fi
if [[ -s "$out/offline_metrics.json" ]]; then
    cat "$out/offline_metrics.json"
    exit 0
fi
[[ -x "$py" && -s "$ck/checkpoint-80.pth" && -d "$images" && -s "$out/sampling.log" ]] ||
    { echo "Missing interpreter, checkpoint or original run: $out" >&2; exit 1; }
if [[ -s "$out/image_dir.txt" && "$(cat "$out/image_dir.txt")" != "$images" ]]; then
    echo "The completed image directory does not match $images" >&2
    exit 1
fi

if [[ $# == 0 && $here == agent ]]; then
    run="$root/scripts/run_on_gpu.sh"
    jobs=$(rjob get --namespace ailab-safeshared --name "$host" 2>&1)
    mapfile -t replicas < <(awk '/replica agent-gpu-l2-1-.*: RUNNING,/ {
        for (i=1;i<=NF;i++) if ($i=="RUNNING,") {split($(i+1),h,".");print h[1]}
    }' <<< "$jobs")
    [[ ${#replicas[@]} == 1 && -n ${replicas[0]} ]] ||
        { echo "Expected exactly one running GPU1 replica." >&2; exit 1; }
    remote=(bash "$entry" --worker "${replicas[0]}")
    bash "$run" --dry-run "$host" "${remote[@]}" >/dev/null
    tmux new-session -d -s "$session" -c "$project" bash -c '
        set -o pipefail
        log=$1
        shift
        "$@" 2>&1 | tee -a "$log"
    ' bash "$out/resume_launcher.log" bash "$run" "$host" "${remote[@]}"
    printf 'tmux %s, see %s/resume_launcher.log\n' "$session" "$out"
    sleep 3
    if ! tmux has-session -t "=$session" 2>/dev/null; then
        tail -n 5 "$out/resume_launcher.log"
        [[ -s "$out/offline_metrics.json" ]] || exit 1
    fi
    exit 0
fi
if [[ $# != 2 || $1 != --worker || $here == agent || $here != "$2" ]]; then
    echo "Run on agent: bash $entry [--dry-run]" >&2
    exit 2
fi
cd -- "$project"
printf '%s GPU1 %s, project %s\n' "$(date -Is)" "$here" "$PWD"
apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)
memory=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)
if [[ -n "$apps" ]] || ! awk '$1 !~ /^[0-9]+$/ || $1 < 24576 {bad=1} END {exit (NR!=8 || bad)}' <<< "$memory"; then
    echo 'GPU1 is busy or does not have 8 GPUs with 24 GiB free each. Check the idle monitor and other jobs. No processes stopped.' >&2
    exit 1
fi
unset GPU_HOST IMAGES_DIR
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 NPROC_PER_NODE=8
export PYTHON_BIN="$py" PATH="${py%/*}:$PATH" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export EVAL_BATCH_SIZE=16 OFFLINE_GPU_MEMORY_FRACTION=0.16 HF_HUB_OFFLINE=1
export NANOGEN_EVALS_ROOT="$root/nanogen-evals" FID_STATS_ROOT="$root/fid_stats"
export PRETRAIN_MODELS_ROOT="$root/pretrain_models" RAEV2_ROOT="$root/jit_cond/RAEv2"
export RAEV2_MODELS_ROOT="$PRETRAIN_MODELS_ROOT/RAEv2"
export RAEV2_CHECKPOINT="$RAEV2_MODELS_ROOT/stage2/imagenet/dinov3l-k7/checkpoint.pt"
export DINO_STAT_PATH="$RAEV2_MODELS_ROOT/stage1/imagenet/dinov3l-k7/stats.pt"
export RAEV2_CONFIG="$RAEV2_ROOT/configs/stage2/sampling/imagenet-dinov3l-k7.yaml"
export PYTHONPATH="$project:$RAEV2_ROOT/src"
exec "${worker[@]}"
