#!/usr/bin/env bash
set -euo pipefail
cd /home/lwx
export CUDA_VISIBLE_DEVICES="${1:-5}"
export CUDA_HOME=/home/lwx/.conda/envs/TCR
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TORCH_CUDA_ARCH_LIST=7.0 MAX_JOBS=4 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 PYTHONPATH=/home/lwx
out=V100/query_optimization/20261011_layout
python baseline/test_query_layout.py --output "$out/CORRECTNESS.json" > "$out/CORRECTNESS.log" 2>&1
compute-sanitizer --tool memcheck --error-exitcode 7 python baseline/test_query_layout.py --output "$out/MEMCHECK.json" > "$out/MEMCHECK.log" 2>&1
compute-sanitizer --tool racecheck --error-exitcode 7 python baseline/test_query_layout.py --focus --output "$out/RACECHECK.json" > "$out/RACECHECK.log" 2>&1
compute-sanitizer --tool synccheck --error-exitcode 7 python baseline/test_query_layout.py --focus --output "$out/SYNCCHECK.json" > "$out/SYNCCHECK.log" 2>&1
