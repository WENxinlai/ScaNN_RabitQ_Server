#!/usr/bin/env bash
set -euo pipefail
cd /home/lwx
sj_env=/home/lwx/.conda/envs/cuvs_env
export SELF_JOIN_GPU="${SELF_JOIN_GPU:-0}"
export CUDA_VISIBLE_DEVICES="$SELF_JOIN_GPU"
export LD_LIBRARY_PATH="$sj_env/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PATH="$sj_env/bin:$PATH"
export CUDA_HOME="$sj_env"
export NVIDIA_TF32_OVERRIDE=0
export CUPY_TF32=0
export CUPY_CACHE_DIR=/tmp/lwx_self_join_20261031/cupy_cache
export OMP_NUM_THREADS=24 OPENBLAS_NUM_THREADS=24 MKL_NUM_THREADS=24
exec "$sj_env/bin/python" -u -m baseline.self_join_adapter.runner "$@"
