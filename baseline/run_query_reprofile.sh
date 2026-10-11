#!/usr/bin/env bash
set -euo pipefail
cd /home/lwx
export CUDA_VISIBLE_DEVICES="${1:-6}"
export CUDA_HOME=/home/lwx/.conda/envs/TCR
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TORCH_CUDA_ARCH_LIST=7.0 MAX_JOBS=4 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 PYTHONPATH=/home/lwx
out=V100/query_optimization/20261011_reprofile
for dataset in LAION SIFT; do
 python baseline/profile_query_accepted.py --dataset "$dataset" --output "$out/$dataset.json" --counter-input-dir /tmp/lwx_query_profile_20261011 > "$out/$dataset.log" 2>&1
done
