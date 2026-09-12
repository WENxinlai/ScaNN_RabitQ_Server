#!/usr/bin/env bash
# Continue the already approved suite, then audit and plot it.
set -euo pipefail
cd "$(dirname "$0")/.."
anns_deadline=$((SECONDS+7200))
while ! python3 -c 'import json; assert json.load(open("V100/anns_confirmed/T2I/ours.json"))["status"]=="complete"' 2>/dev/null; do
  if (( SECONDS > anns_deadline )); then
    echo 'Timed out waiting for T2I Ours; preserved incomplete result.'
    exit 1
  fi
  if ! pgrep -f '^/home/lwx/.conda/envs/TCR/bin/python -u baseline/benchmark_anns_confirmed.py --dataset Text2Image/base.1M.fbin' >/dev/null; then
    echo 'T2I Ours process exited before recording completion; inspect preserved output.'
    exit 1
  fi
  sleep 5
done
bash baseline/run_anns_confirmed_repeats.sh
python3 - <<'PY'
import json
from pathlib import Path
root=Path('V100/anns_confirmed')
selection={
 'files':{f'{d}/{m}':f'{d}/{m}_repeat.json' for d in ['SIFT','T2I'] for m in ['cagra','ggnn']},
 'reason':'Complete independent repeats of all graph settings after severe first-run GGNN timing variability. T2I CAGRA additionally uses the explicitly approved 512/1024 candidate-pool extension. Use the whole repeat, not per-point fastest values across runs. Ours uses its original full run.',
 'original_runs_preserved':True}
for name in selection['files'].values():
 assert json.loads((root/name).read_text())['status']=='complete'
(root/'RUN_SELECTION.json').write_text(json.dumps(selection,indent=2)+'\n')
PY
python3 baseline/check_anns_confirmed_results.py
/home/lwx/.conda/envs/TCR/bin/python draw/draw_anns_confirmed.py
