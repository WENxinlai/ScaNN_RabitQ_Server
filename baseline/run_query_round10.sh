#!/usr/bin/env bash
set -euo pipefail
cd /home/lwx
export CUDA_VISIBLE_DEVICES="${1:-5}" CUDA_HOME=/home/lwx/.conda/envs/TCR
export PATH="$CUDA_HOME/bin:$PATH" LD_LIBRARY_PATH="$CUDA_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TORCH_CUDA_ARCH_LIST=7.0 MAX_JOBS=4 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 PYTHONPATH=/home/lwx
out=V100/query_optimization/20261011_prefetch_transfer
python - <<'PY'
import json
from pathlib import Path
p=Path('V100/query_optimization/20261011_prefetch_transfer')
for name,count in [('CORRECTNESS',47),('MEMCHECK',47),('RACECHECK',20),('SYNCCHECK',20),('CONTEXT_CORRECTNESS',6),('CONTEXT_MEMCHECK',6)]:
 r=json.loads((p/f'{name}.json').read_text());assert r['status']=='passed' and r['count']==count
for name in ['MEMCHECK','SYNCCHECK','CONTEXT_MEMCHECK']:assert 'ERROR SUMMARY: 0 errors' in (p/f'{name}.log').read_text()
assert 'RACECHECK SUMMARY: 0 hazards' in (p/'RACECHECK.log').read_text()
PY
for dataset in LAION SIFT; do
 python baseline/benchmark_query_round10.py --dataset "$dataset" --output "$out/$dataset.json" > "$out/$dataset.log" 2>&1
done
