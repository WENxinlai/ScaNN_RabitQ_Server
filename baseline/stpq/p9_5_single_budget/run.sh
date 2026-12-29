#!/bin/bash
set -euo pipefail
cd /home/lwx
[[ $(git branch --show-current) = main ]]
export CUDA_HOME=/home/lwx/.conda/envs/TCR
export PATH="$CUDA_HOME/bin:$PATH" PYTHONDONTWRITEBYTECODE=1 MAX_JOBS=2 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=2
export P95_RUN=${P95_RUN:-run_20261229_01}
[[ $P95_RUN =~ ^run_[0-9]{8}_[0-9]+$ ]]
t=/tmp/lwx_p95_${P95_RUN#run_}
mkdir -p "$t"
export TORCH_EXTENSIONS_DIR="$t/ext" MPLCONFIGDIR="$t/mpl" CUPY_CACHE_DIR="$t/cupy"
stage=$1; shift
if [[ "$stage" =~ ^(build|query|dedup)$ ]];then
 export CUDA_VISIBLE_DEVICES=$(nvidia-smi -i "${P95_DEVICE:?Specify reserved idle GPU}" --query-gpu=uuid --format=csv,noheader)
fi
python -u -m "baseline.stpq.p9_5_single_budget.$stage" "$@"
