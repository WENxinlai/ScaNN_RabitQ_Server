#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
join_env=/home/lwx/.conda/envs/cuvs_env
join_previous=
for join_arg in "$@"; do
  if [[ "$join_arg" == --prepare-only || ( "$join_previous" == --algorithm && "$join_arg" == ours ) ]]; then
    join_env=/home/lwx/.conda/envs/TCR
  fi
  join_previous="$join_arg"
done
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export LD_LIBRARY_PATH="$join_env/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PATH="$join_env/bin:$PATH"
export CUDA_HOME="$join_env"
export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
export MAX_JOBS=4
exec "$join_env/bin/python" -u baseline/benchmark_similarity_join.py "$@"
