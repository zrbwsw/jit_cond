#!/usr/bin/env bash
# GPU-node worker for the PixelDiT2 sampler and the JiT offline evaluation protocol.
set -euo pipefail
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
jit_eval="$project_root/../jit_cond_dino_two_stage_1122_raev2_no_tdinopixel_01_select_layer_patch_gate_ig_pred"
output_dir="$1"
num_images="$2"
shift 2

mkdir -p -- "$output_dir"
exec 9>"$output_dir/.offline_eval.lock"
flock -n 9 || { echo "Another offline evaluation is running in $output_dir" >&2; exit 1; }
report="$output_dir/offline_metrics.json"
if [[ -s "$report" ]]; then
    cat -- "$report"
    exit 0
fi

evaluator=(env PYTHONPATH="$jit_eval${PYTHONPATH:+:$PYTHONPATH}" "$PYTHON_BIN" -m evaluation.evaluate_fdr6
    --cache-root "$NANOGEN_EVALS_ROOT" --metrics fid,inception_score,fdr6)
"${evaluator[@]}" --check-assets > "$output_dir/evaluation_assets.json.incomplete"
mv -- "$output_dir/evaluation_assets.json.incomplete" "$output_dir/evaluation_assets.json"

image_dir="${IMAGES_DIR:-}"
if [[ -z "$image_dir" ]]; then
    if [[ ! -s "$output_dir/image_dir.txt" ]]; then
        bash "$project_root/sh/sample_pixel.sh" "$@" 2>&1 | tee -a "$output_dir/sampling.log"
    fi
    IFS= read -r image_dir < "$output_dir/image_dir.txt"
fi
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES%%,*}" "${evaluator[@]}" \
    --images "$image_dir" --expected-count "$num_images" --device cuda --batch-size "$EVAL_BATCH_SIZE" \
    --output-json "$report" 2>&1 | tee -a "$output_dir/offline_metrics.log"
