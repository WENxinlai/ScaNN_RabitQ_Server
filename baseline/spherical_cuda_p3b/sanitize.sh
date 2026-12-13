#!/usr/bin/env bash
set -euo pipefail
ROOT=/home/lwx
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PATH="$ROOT/.conda/envs/TCR/bin:$PATH"
export CUDA_HOME="$ROOT/.conda/envs/TCR" CUDA_PATH="$ROOT/.conda/envs/TCR"
export CUDA_VISIBLE_DEVICES=GPU-952b1de7-77f8-dae7-f999-e528d88879b8
export NVIDIA_TF32_OVERRIDE=0 TORCH_CUDA_ARCH_LIST=7.0 MAX_JOBS=2
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
export TORCH_EXTENSIONS_DIR="$ROOT/.cache/spherical_cuda_p3b/extensions"
export PYTHONDONTWRITEBYTECODE=1
exec "$ROOT/.conda/envs/TCR/bin/compute-sanitizer" --tool "$1" --error-exitcode 99 "$ROOT/.conda/envs/TCR/bin/python" -u -m baseline.spherical_cuda_p3b.test_ops
