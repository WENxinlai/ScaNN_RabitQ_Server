#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export LD_LIBRARY_PATH="/home/lwx/.conda/envs/TCR/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="/home/lwx/.cache/similarity_join/ggnn-python${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
export GLOG_minloglevel=1
exec /home/lwx/.conda/envs/TCR/bin/python -u baseline/benchmark_ggnn_join.py "$@"
