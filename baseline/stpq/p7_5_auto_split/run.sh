#!/usr/bin/env bash
# A separate run ID is mandatory for a fresh reproduction.
set -euo pipefail
cd /home/lwx
: "${P75_RUN:?Set P75_RUN to a new run name, or resume an incomplete run}"
[[ "$P75_RUN" =~ ^run_[0-9]{8}_[0-9]+$ ]] || exit 2
[[ "$(git branch --show-current)" == main ]]
export P75_RUN PYTHONDONTWRITEBYTECODE=1 CUDA_HOME=/home/lwx/.conda/envs/TCR
export PATH="$CUDA_HOME/bin:$PATH" OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=2 MAX_JOBS=2
export TORCH_EXTENSIONS_DIR="/home/lwx/.cache/stpq/p7_5_auto_split/$P75_RUN/extensions"
p=$CUDA_HOME/bin/python
v=V100/stpq/p7_5_auto_split/$P75_RUN
if [[ -e "$v/AUDIT.json" ]]; then echo 'Run already archived.'; exit 0; fi
if [[ ! -f "$v/PROTOCOL.md" ]]; then
    mkdir -p "$v"
    cp V100/stpq/p7_5_auto_split/run_20261226_01/{PROTOCOL,METHOD}.md "$v/"
fi
runner() {
    local stage=$1
    shift
    "$p" -Bu -m "baseline.stpq.p7_5_auto_split.$stage" "$@"
}
runner rules
if [[ ! -f "$v/EXPERIMENT_LOCK.json" ]]; then
    runner archive
    runner common
fi
runner launch gpu
if [[ ! -f "$v/FOLDS.json" ]]; then runner train; fi
runner launch control
runner launch select75
if [[ ! -f "$v/SELECTOR_LOCK.json" ]]; then runner seal; fi
runner ablate
runner launch rebuild
runner launch formal75
if [[ ! -f "$v/SUPPLEMENT.json" ]]; then runner supplement plan; fi
runner launch supplement
runner supplement analyze
for stage in results insights extra diagnostic ranking state_analysis plots report audit; do
    runner "$stage"
done
