#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
query_env=/home/lwx/.conda/envs/TCR
export PATH="$query_env/bin:$PATH" CUDA_HOME="$query_env"
export LD_LIBRARY_PATH="$query_env/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TORCH_CUDA_ARCH_LIST=7.0 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MAX_JOBS=4
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
exec "$query_env/bin/python" -u baseline/queue_query_round2.py "$@"
