#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
build_env=/home/lwx/.conda/envs/TCR
export PATH="$build_env/bin:$PATH" CUDA_HOME="$build_env"
export LD_LIBRARY_PATH="$build_env/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TORCH_CUDA_ARCH_LIST=7.0 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MAX_JOBS=4
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
exec "$build_env/bin/python" -u baseline/benchmark_index_build.py "$@"
