#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
anns_env=/home/lwx/.conda/envs/TCR
for ((anns_i=1;anns_i<=$#;anns_i++)); do
  if [[ "${!anns_i}" == --algorithm ]]; then
    anns_j=$((anns_i+1))
    if [[ "${!anns_j}" == cagra ]]; then anns_env=/home/lwx/.conda/envs/cuvs_env; fi
  fi
done
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export LD_LIBRARY_PATH="$anns_env/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PATH="$anns_env/bin:$PATH"
export CUDA_HOME="$anns_env"
export PYTHONPATH="/home/lwx/.cache/similarity_join/ggnn-python${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MAX_JOBS=4 GLOG_minloglevel=1
exec "$anns_env/bin/python" -u baseline/benchmark_anns_confirmed.py "$@"
