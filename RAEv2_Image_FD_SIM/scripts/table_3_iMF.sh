#!/usr/bin/env bash
# ImageNet 256, RAEv2 DDT-XL, one NFE. Run once per node with a shared output root.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export NNODES="${NNODES:-1}" NPROC_PER_NODE="${GPUS_PER_NODE:-8}"
global_batch="${GLOBAL_BSZ:-1024}"
root="${OUTPUT_DIR:-$PWD/outputs/table3-imf-ddt-xl-b$global_batch}"
root="$(realpath -m -- "$root")"
config="$PWD/configs/table3_imf_h200.yaml"
arch="$PWD/configs/ddt-xl-k7-1nfe.yaml"
case "${OBJECTIVE:-both}" in
    both) objectives=(inception sim) ;;
    inception|sim) objectives=("$OBJECTIVE") ;;
    *) echo "OBJECTIVE must be both, inception or sim" >&2; exit 2 ;;
esac

for objective in "${objectives[@]}"; do
    export OUTPUT_DIR="$root/fd-$objective"
    unset RESUME
    if [[ -f "$OUTPUT_DIR/last.pt" ]]; then export RESUME="$OUTPUT_DIR/last.pt"; fi
    args=(--fd-config "$config" --config "$arch" "global_batch=$global_batch")
    if [[ "$objective" == inception ]]; then args+=(--only-inception); fi
    bash run.sh train "${args[@]}"
done

# Training is synchronized across nodes. The final PNG evaluator runs on node zero.
if [[ "${NODE_RANK:-0}" != 0 || "${FINAL_EVAL:-1}" == 0 ]]; then exit 0; fi
export NNODES=1 COUNT=50000
for objective in "${objectives[@]}"; do
    train_dir="$root/fd-$objective"
    for weights in ddt ddt-edm250 ddt-edm500 ddt-edm1000 ddt-edm2000; do
        export CHECKPOINT="$train_dir/$weights-step-125000.pt"
        export OUTPUT_DIR="$train_dir/eval/$weights"
        export SAMPLE_DIR="$OUTPUT_DIR/images"
        if [[ -s "$OUTPUT_DIR/image-metrics.json" ]]; then continue; fi
        mkdir -p "$OUTPUT_DIR"
        if [[ ! -d "$SAMPLE_DIR" ]]; then
            pending="$(mktemp -d "$OUTPUT_DIR/sampling-XXXXXXXX")"
            SAMPLE_DIR="$pending" bash run.sh sample --fd-config "$config" --config "$arch" --count "$COUNT"
            mv -T -- "$pending" "$SAMPLE_DIR"
        fi
        bash run.sh metrics
    done
done
