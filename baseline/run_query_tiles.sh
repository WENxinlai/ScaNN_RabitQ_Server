#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
query_opt_env=/home/lwx/.conda/envs/TCR
export PATH="$query_opt_env/bin:$PATH" CUDA_HOME="$query_opt_env"
export LD_LIBRARY_PATH="$query_opt_env/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TORCH_CUDA_ARCH_LIST=7.0 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MAX_JOBS=4
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
case "${1:-test}" in
 test) exec "$query_opt_env/bin/python" -u baseline/test_query_tiles.py ;;
 benchmark) exec "$query_opt_env/bin/python" -u baseline/benchmark_query_tiles.py ;;
 large-batch) exec "$query_opt_env/bin/python" -u baseline/benchmark_query_split_large_batch.py ;;
 memcheck) exec "$query_opt_env/bin/compute-sanitizer" --tool memcheck --error-exitcode 1 "$query_opt_env/bin/python" -u baseline/test_query_tiles.py ;;
 *) echo 'usage: run_query_tiles.sh {test|benchmark|large-batch|memcheck}' >&2; exit 2 ;;
esac
