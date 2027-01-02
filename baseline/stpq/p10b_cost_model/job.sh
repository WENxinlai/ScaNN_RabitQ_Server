#!/bin/bash
# Run under a private tmux server. Persistent logs include failed attempts.
set -euo pipefail
umask 077
cd /home/lwx
test "$(git branch --show-current)" = main
t=/tmp/lwx_p10b_20270102_01
mkdir -p "$t"
kind=${1:?offline or GPU job}; shift
[[ $kind =~ ^(offline|gpu[0-7])$ ]] || exit 2
if [[ ${1:-} != --worker ]]; then
  tmux -L lwx_p10b_0102 new-session -d -s "$kind" "exec bash baseline/stpq/p10b_cost_model/job.sh $kind --worker"
  echo "session=$kind log=$t/$kind.log status=$t/$kind.status"
  exit
fi
exec 9>"$t/$kind.lock"
flock -n 9 || exit 3
exec >>"$t/$kind.log" 2>&1
echo "RUNNING $$ $(date -Is)" | tee "$t/$kind.status"
trap 'code=$?; echo "EXIT $code $(date -Is)" | tee "$t/$kind.status"' EXIT
export CUDA_HOME=/home/lwx/.conda/envs/TCR
export PATH="$CUDA_HOME/bin:$PATH" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MAX_JOBS=2 OMP_NUM_THREADS=3
export TORCH_EXTENSIONS_DIR="$t/ext" MPLCONFIGDIR="$t/mpl" CUPY_CACHE_DIR="$t/cupy"
pkg=baseline.stpq.p10b_cost_model
if [[ $kind == offline ]];then
  export CUDA_VISIBLE_DEVICES=''
  for module in core selection history; do
    echo "$(date -Is) $module"
    python -u -m "$pkg.$module"
  done
else
  test -s "$t/$kind.plan"
  export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i "${kind#gpu}" --query-gpu=uuid --format=csv,noheader)"
  test -n "$CUDA_VISIBLE_DEVICES"
  while read -r dataset;do
    python -u -m "$pkg.measure" "$dataset"
  done < "$t/$kind.plan"
fi
