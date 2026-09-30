#!/usr/bin/env bash
set -euo pipefail
ROOT=/home/lwx
NV="$ROOT/.venvs/nemo_curator/lib/python3.11/site-packages"
TCR="$ROOT/.conda/envs/TCR"
export PATH="$TCR/bin:$PATH"
export CUDA_PATH="$TCR" CUDA_HOME="$TCR" TORCH_CUDA_ARCH_LIST=7.0 MAX_JOBS=2
export PYTHONPATH="$ROOT:$ROOT/baseline${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export LD_LIBRARY_PATH="$TCR/lib:$TCR/lib/python3.10/site-packages/cusparselt/lib"
for d in "$NV"/lib*/lib64 "$NV"/*.libs "$NV"/nvidia/*/lib "$TCR"/lib/python3.10/site-packages/nvidia/*/lib; do
  if [[ -d "$d" ]]; then export LD_LIBRARY_PATH="$LD_LIBRARY_PATH:$d"; fi
done
exec "$ROOT/.venvs/nemo_curator/bin/python" "$@"
