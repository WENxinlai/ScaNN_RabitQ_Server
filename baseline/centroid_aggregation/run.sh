#!/usr/bin/env bash
set -euo pipefail
cd /home/lwx
export CUDA_HOME=/home/lwx/.conda/envs/TCR
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export TORCH_CUDA_ARCH_LIST=7.0 MAX_JOBS=2 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
exec "$CUDA_HOME/bin/python" baseline/centroid_aggregation/run.py "$@"
