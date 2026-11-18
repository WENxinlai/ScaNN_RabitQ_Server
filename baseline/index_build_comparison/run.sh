#!/usr/bin/env bash
set -euo pipefail
cd /home/lwx
build_gpu="$1"; build_method="$2"; shift 2
export CUDA_VISIBLE_DEVICES="$build_gpu" NVIDIA_TF32_OVERRIDE=0 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 NUMEXPR_NUM_THREADS=8
export PYTHONPATH=/home/lwx:/home/lwx/baseline
case "$build_method" in
  nemo|semhash)
    exec bash baseline/dedup_extensions/run.sh "$build_gpu" "$build_method" "$@" ;;
  ivf_rabitq)
    build_env=/home/lwx/.conda/envs/cuvs_bench_env ;;
  scann)
    export CUDA_VISIBLE_DEVICES=''
    build_env=/home/lwx/.conda/envs/cuvs_env ;;
  ivf_flat|ivf_pq)
    build_env=/home/lwx/.conda/envs/cuvs_env ;;
  *) exit 2 ;;
esac
export LD_LIBRARY_PATH="$build_env/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PATH="$build_env/bin:$PATH"
exec "$build_env/bin/python" "$@"
