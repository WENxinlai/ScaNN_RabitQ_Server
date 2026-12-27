#!/usr/bin/env bash
set -euo pipefail
cd /home/lwx
export P8_RUN=${P8_RUN:-run_20261226_01}
[[ $P8_RUN =~ ^run_[0-9]{8}_[0-9]+$ && $(git branch --show-current) == main ]]
y=V100/stpq/p8_system/$P8_RUN
z=/home/lwx/.cache/stpq/p8_system/$P8_RUN
export CUDA_HOME=/home/lwx/.conda/envs/TCR
export PATH="$CUDA_HOME/bin:$PATH" OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=2 MAX_JOBS=2
export PYTHONDONTWRITEBYTECODE=1 TORCH_EXTENSIONS_DIR="$z/extensions" MPLCONFIGDIR="$z/mpl" CUPY_CACHE_DIR="$z/cupy"
mkdir -p "$z" "$y"
p=$CUDA_HOME/bin/python
m=baseline.stpq.p8_system
stage=${1:-all}
shift || true
case "$stage" in
 repeat|freeze|seal|report|audit|redraw) "$p" -m "$m.$stage" "$@" ;;
 aux)
   if (( $# == 0 )); then
     set -- DBPEDIA DEEP256 COHERE GIST LAION_S100 LAION_S101 LAION_S102
   fi
   missing=()
   for d in "$@"; do
     if [[ ! -f "$y/$d/aux.done" && ! -f "$y/$d/aux_resume.done" ]]; then missing+=("$d"); fi
   done
   if (( ${#missing[@]} )); then
     "$p" -m "$m.launch" aux_resume "${missing[@]}"
   fi ;;
 all)
   [[ -e "$y/EXPERIMENT_LOCK.json" ]] || bash "$0" repeat
   for st in preflight build seal diagnostics evaluate aux; do bash "$0" "$st"; done
   bash "$0" deep DEEP256
   bash "$0" dedup COHERE LAION_S100
   bash "$0" report
   bash "$0" audit ;;
 *) "$p" -m "$m.launch" "$stage" "$@" ;;
esac
