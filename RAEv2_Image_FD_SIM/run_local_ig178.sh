#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export PYTHON_BIN=/data0/zhangruobei/anaconda3/envs/irepa/bin/python
export RAEV2_MODELS_ROOT=/data0/datasets/raev2-models-k7
export NANOGEN_EVALS_ROOT=/data0/zhangruobei/Work/Pixel_Diffusion/nanogen-evals
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 NPROC_PER_NODE=8
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
export OUTPUT_DIR="$PWD/outputs/ddt-xl-k7-image-fd-sim-ig1.78-b128"
export DDT_CHECKPOINT="$RAEV2_MODELS_ROOT/stage2/imagenet/dinov3l-k7/checkpoint.pt"
config="$PWD/configs/ddt-xl-k7-1nfe-ig1.78.yaml"
mkdir -p "$OUTPUT_DIR"
exec > >(tee -a "$OUTPUT_DIR/launcher.log") 2>&1
date -Is
bash run.sh train --config "$config" global_batch=128 steps=5000
export CHECKPOINT="$OUTPUT_DIR/ddt-step-005000.pt" SAMPLE_DIR="$OUTPUT_DIR/images"
bash run.sh sample --config "$config" --count 50000
bash run.sh metrics
date -Is
