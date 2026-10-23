#!/usr/bin/env bash
set -euo pipefail
cd /home/lwx
export CUDA_VISIBLE_DEVICES="${1:-5}"
export CUDA_HOME=/home/lwx/.conda/envs/TCR
export PATH="$CUDA_HOME/bin:$PATH" LD_LIBRARY_PATH="$CUDA_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH=/home/lwx TORCH_CUDA_ARCH_LIST=7.0 MAX_JOBS=4 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
out="${2:-V100/similarity_join_analysis/20261023_stage_v1}"
test -f "$out/CORRECTNESS.json"
# Check both destinations before starting either dataset. Never truncate old logs.
for dataset in T2I SIFT; do
  test ! -e "$out/$dataset.json"
  test ! -e "$out/$dataset.log"
done
set -o noclobber
for dataset in T2I SIFT; do
  python -m baseline.similarity_join_analysis.profile --dataset "$dataset" --output "$out/$dataset.json" > "$out/$dataset.log" 2>&1
done
