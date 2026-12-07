#!/usr/bin/env bash
set -euo pipefail
cd /home/lwx
method="$1"; shift
export CUDA_VISIBLE_DEVICES=GPU-e6b436bb-a0cb-728d-ac48-6872928ab120
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 NUMEXPR_NUM_THREADS=8
export NVIDIA_TF32_OVERRIDE=0 PYTHONDONTWRITEBYTECODE=1 TORCH_CUDA_ARCH_LIST=7.0 MAX_JOBS=2
export PYTHONPATH=/home/lwx:/home/lwx/baseline
export PATH=/home/lwx/.conda/envs/TCR/bin:$PATH
export CUDA_HOME=/home/lwx/.conda/envs/TCR
case "$method" in
  ours|original)
    exec /home/lwx/.conda/envs/TCR/bin/python -u -m baseline.e2e_dedup.worker "$@" "$method" ;;
  semhash)
    export CUDA_VISIBLE_DEVICES=''
    exec /home/lwx/.venvs/semhash_sift_20261111/bin/python -u -m baseline.e2e_dedup.worker "$@" "$method" ;;
  nemo)
    export PYTHONPATH=/home/lwx/.cache/semantic_dedup_incremental/20261111_baseline_integration/nemo_overlay:$PYTHONPATH
    exec bash baseline/nemo_adapter/run.sh -u -m baseline.e2e_dedup.worker "$@" "$method" ;;
esac
