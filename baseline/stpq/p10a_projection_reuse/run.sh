#!/bin/bash
set -euo pipefail
cd /home/lwx
test "$(git branch --show-current)" = main
export CUDA_HOME=/home/lwx/.conda/envs/TCR
export PATH="$CUDA_HOME/bin:$PATH" PYTHONDONTWRITEBYTECODE=1 MAX_JOBS=2 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=2
t=/tmp/lwx_p10a_20261229_01
mkdir -p "$t"
export TORCH_EXTENSIONS_DIR="$t/ext" MPLCONFIGDIR="$t/mpl" CUPY_CACHE_DIR="$t/cupy"
step=$1; shift
if [[ $step =~ ^(combo|dev|verify|bench|query|dedup|probe)$ ]];then
  export CUDA_VISIBLE_DEVICES=$(nvidia-smi -i "${GPU:?}" --query-gpu=uuid --format=csv,noheader)
fi
python -u -m "baseline.stpq.p10a_projection_reuse.$step" "$@"
