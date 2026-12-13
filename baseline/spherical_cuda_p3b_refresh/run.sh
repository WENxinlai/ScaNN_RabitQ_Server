#!/usr/bin/env bash
set -euo pipefail
ROOT=/home/lwx
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PATH="$ROOT/.conda/envs/TCR/bin:$PATH"
export CUDA_HOME="$ROOT/.conda/envs/TCR" CUDA_PATH="$ROOT/.conda/envs/TCR"
export CUDA_VISIBLE_DEVICES=GPU-022330b5-aa0d-d332-e9b9-37000c182b19
export NVIDIA_TF32_OVERRIDE=0 TORCH_CUDA_ARCH_LIST=7.0 MAX_JOBS=2
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
export TORCH_EXTENSIONS_DIR="$ROOT/.cache/spherical_cuda_p3b/extensions"
export PYTHONDONTWRITEBYTECODE=1
exec "$ROOT/.conda/envs/TCR/bin/python" -u -m "$@"
