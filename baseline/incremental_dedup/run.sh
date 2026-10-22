#!/usr/bin/env bash
set -euo pipefail
cd /home/lwx
gpu="$1"; method="$2"; shift 2
export CUDA_VISIBLE_DEVICES="$gpu" NVIDIA_TF32_OVERRIDE=0
export CUDA_HOME=/home/lwx/.conda/envs/TCR CUDA_PATH=/home/lwx/.conda/envs/TCR
export PATH="$CUDA_HOME/bin:$PATH" LD_LIBRARY_PATH="$CUDA_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TORCH_CUDA_ARCH_LIST=7.0 MAX_JOBS=2 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export PYTHONPATH=/home/lwx:/home/lwx/baseline PYTHONDONTWRITEBYTECODE=1
if [[ "$method" == nemo ]]; then
  exec bash baseline/nemo_adapter/run.sh "$@"
elif [[ "$method" == ours || "$method" == prepare ]]; then
  exec /home/lwx/.conda/envs/TCR/bin/python "$@"
else
  echo 'Expected nemo, ours, or prepare' >&2
  exit 2
fi
