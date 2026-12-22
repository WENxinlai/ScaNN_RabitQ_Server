#!/usr/bin/env bash
set -euo pipefail
cd /home/lwx
export PYTHONDONTWRITEBYTECODE=1
export STPQ_P5_RUN="${STPQ_P5_RUN:-run_20261222_01}"
py=/home/lwx/.conda/envs/TCR/bin/python
out="V100/stpq/p5_lite/$STPQ_P5_RUN"
# Resume existing immutable locks. Never rerun the authorized cleanup automatically.
test -f "$out/EXPERIMENT_LOCK.json"
test -f "$out/APPROVAL.json"
test -f "$out/SMOKE_TEST.json"
for ds in DEEP256 DBPEDIA COHERE GIST LAION_S100 LAION_S101 LAION_S102; do
 if [[ ! -f "$out/$ds/selection/SELECTION_LOCK.json" ]]; then
  "$py" -m baseline.stpq.p5_lite.launch calibrate --dataset "$ds"
 fi
done
# Further phases must wait until prior workers complete. These commands refuse
# absent locks; launch dynamically checks idle GPUs and preserves formal affinity.
printf '%s\n' 'Monitor logs; then seal all choices, run diagnostics, worker and cost per dataset. See RUN_COMMANDS.md.'
