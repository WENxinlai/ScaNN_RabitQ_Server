#!/usr/bin/env bash
set -euo pipefail
cd /home/lwx
export CUDA_VISIBLE_DEVICES="${1:-5}" CUDA_HOME=/home/lwx/.conda/envs/TCR
export PATH="$CUDA_HOME/bin:$PATH" LD_LIBRARY_PATH="$CUDA_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TORCH_CUDA_ARCH_LIST=7.0 MAX_JOBS=4 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 PYTHONPATH=/home/lwx
out=V100/query_optimization/20261011_prefetch_transfer
for name in CORRECTNESS MEMCHECK RACECHECK SYNCCHECK CONTEXT_CORRECTNESS CONTEXT_MEMCHECK; do test ! -e "$out/$name.json"; done
python baseline/test_query_prefetch_transfer.py --output "$out/CORRECTNESS.json" > "$out/CORRECTNESS.log" 2>&1
compute-sanitizer --tool memcheck --error-exitcode 9 python baseline/test_query_prefetch_transfer.py --output "$out/MEMCHECK.json" > "$out/MEMCHECK.log" 2>&1
for tool in racecheck synccheck; do
 name=$(echo "$tool" | tr '[:lower:]' '[:upper:]')
 compute-sanitizer --tool "$tool" --error-exitcode 9 python baseline/test_query_prefetch_transfer.py --focus --output "$out/$name.json" > "$out/$name.log" 2>&1
done
python baseline/test_query_prefetch_context.py --output "$out/CONTEXT_CORRECTNESS.json" > "$out/CONTEXT_CORRECTNESS.log" 2>&1
compute-sanitizer --tool memcheck --error-exitcode 9 python baseline/test_query_prefetch_context.py --output "$out/CONTEXT_MEMCHECK.json" > "$out/CONTEXT_MEMCHECK.log" 2>&1
