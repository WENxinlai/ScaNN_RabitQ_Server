#!/usr/bin/env bash
set -euo pipefail
cd /home/lwx
[[ $(git branch --show-current) == main ]]
export EVIDENCE_RUN=${EVIDENCE_RUN:-run_20261227_01}
[[ $EVIDENCE_RUN =~ ^run_[0-9]{8}_[0-9]+$ ]]
export CUDA_HOME=/home/lwx/.conda/envs/TCR PATH="/home/lwx/.conda/envs/TCR/bin:$PATH"
export PYTHONDONTWRITEBYTECODE=1 MAX_JOBS=2 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=2
z=/tmp/lwx_final_evidence_${EVIDENCE_RUN#run_}
mkdir -p "$z" "V100/stpq/final_evidence/$EVIDENCE_RUN"
export TORCH_EXTENSIONS_DIR="$z/ext" MPLCONFIGDIR="$z/mpl" CUPY_CACHE_DIR="$z/cupy"
m=baseline.stpq.final_evidence
case "$1" in
  redraw) python -m "$m.paper" ;;
  cpu) for s in offline analyze paper report audit;do python -m "$m.$s";done ;;
  *) python -m "$m.$1" "${@:2}" ;;
esac
