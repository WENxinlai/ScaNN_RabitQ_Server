#!/usr/bin/env bash
set -euo pipefail
cd /home/lwx
sj_env=/home/lwx/.conda/envs/TCR
export SELF_JOIN_GPU="${SELF_JOIN_GPU:-0}"
export CUDA_VISIBLE_DEVICES="$SELF_JOIN_GPU"
export PATH="$sj_env/bin:$PATH"
export CUDA_HOME="$sj_env"
export LD_LIBRARY_PATH="$sj_env/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TORCH_CUDA_ARCH_LIST=7.0
export TORCH_EXTENSIONS_DIR=/tmp/lwx_self_join_l2/torch_extensions
export MAX_JOBS=2
export NVIDIA_TF32_OVERRIDE=0
export OMP_NUM_THREADS=24 OPENBLAS_NUM_THREADS=24 MKL_NUM_THREADS=24
exec "$sj_env/bin/python" -u -m "$@"
