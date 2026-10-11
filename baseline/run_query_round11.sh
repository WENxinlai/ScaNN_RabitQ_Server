#!/usr/bin/env bash
set -euo pipefail
cd /home/lwx
export CUDA_VISIBLE_DEVICES="${1:-5}" CUDA_HOME=/home/lwx/.conda/envs/TCR
export PATH="$CUDA_HOME/bin:$PATH" LD_LIBRARY_PATH="$CUDA_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TORCH_CUDA_ARCH_LIST=7.0 MAX_JOBS=4 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 PYTHONPATH=/home/lwx
out=V100/query_optimization/20261011_sift_twowarp
python - <<'PY'
import json
from pathlib import Path
p=Path('V100/query_optimization/20261011_sift_twowarp')
for name,count in [('CORRECTNESS',16),('MEMCHECK',16),('RACECHECK',7),('SYNCCHECK',7),('CONTEXT_CORRECTNESS',2),('CONTEXT_MEMCHECK',2)]:
 r=json.loads((p/f'{name}.json').read_text());assert r['status']=='passed' and r['count']==count
for name in ['MEMCHECK','SYNCCHECK','CONTEXT_MEMCHECK']:assert 'ERROR SUMMARY: 0 errors' in (p/f'{name}.log').read_text()
assert 'RACECHECK SUMMARY: 0 hazards' in (p/'RACECHECK.log').read_text()
PY
for dataset in SIFT; do
 python baseline/benchmark_query_round11.py --dataset "$dataset" --output "$out/$dataset.json" > "$out/$dataset.log" 2>&1
done
