#!/usr/bin/env bash
set -euo pipefail
cd /home/lwx
: "${P76_RUN:?Set a new run ID or the ID of an interrupted run}"
[[ "$P76_RUN" =~ ^run_[0-9]{8}_[0-9]+$ ]]
[[ "$(git branch --show-current)" == main ]]
export P76_RUN PYTHONDONTWRITEBYTECODE=1 CUDA_HOME=/home/lwx/.conda/envs/TCR
export PATH="$CUDA_HOME/bin:$PATH" OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=2 MAX_JOBS=2
export TORCH_EXTENSIONS_DIR="/home/lwx/.cache/stpq/p7_6_budget/$P76_RUN/extensions"
p=$CUDA_HOME/bin/python
n=baseline/stpq/p7_6_budget
y=V100/stpq/p7_6_budget/$P76_RUN
m=baseline.stpq.p7_6_budget
if [[ -e $y/AUDIT.json ]]; then echo 'Already archived.'; exit 0; fi
mkdir -p "$y" "$TORCH_EXTENSIONS_DIR"
if [[ ! -e $y/PROTOCOL.md ]]; then
    cp V100/stpq/p7_6_budget/run_20261226_01/{PROTOCOL,METHOD}.md "$y/"
fi
if [[ ! -e $y/EXPERIMENT_LOCK.json ]]; then "$p" -m "$m.common"; fi
if [[ ! -e $y/SELECTOR_LOCK.json ]]; then
    "$p" -m "$m.launch" preflight
    bash "$n/loop.sh"
    if [[ -e "$y/GATE_2.json" ]]; then "$p" -m "$m.launch" verify; fi
fi
bash "$n/accept.sh"
for task in archive diagnose economics outcomes plots report audit; do
    "$p" -m "$m.$task"
done
