#!/usr/bin/env bash
set -euo pipefail
cd /home/lwx
gpu="$1"; method="$2"; shift 2
export CUDA_VISIBLE_DEVICES="$gpu" NVIDIA_TF32_OVERRIDE=0 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 NUMEXPR_NUM_THREADS=8
export PYTHONPATH=/home/lwx:/home/lwx/baseline
case "$method" in
  semhash)
    export CUDA_VISIBLE_DEVICES=''
    exec /home/lwx/.venvs/semhash_sift_20261111/bin/python "$@" ;;
  semdedup)
    exec /home/lwx/.venvs/semdedup_sift_20261111/bin/python "$@" ;;
  nemo)
    export PYTHONPATH=/home/lwx/.cache/semantic_dedup_incremental/20261111_baseline_integration/nemo_overlay:$PYTHONPATH
    exec bash baseline/nemo_adapter/run.sh "$@" ;;
  ours)
    exec bash baseline/incremental_dedup/run.sh "$gpu" ours "$@" ;;
  *) exit 2 ;;
esac
