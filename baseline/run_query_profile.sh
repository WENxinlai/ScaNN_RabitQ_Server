#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
query_profile_env=/home/lwx/.conda/envs/TCR
export PATH="$query_profile_env/bin:$PATH" CUDA_HOME="$query_profile_env"
export LD_LIBRARY_PATH="$query_profile_env/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TORCH_CUDA_ARCH_LIST=7.0 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MAX_JOBS=4
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
exec "$query_profile_env/bin/python" -u baseline/profile_query_pipeline.py "$@"
