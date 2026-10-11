#!/usr/bin/env bash
set -euo pipefail
cd /home/lwx
export CUDA_VISIBLE_DEVICES="${1:-5}"
export CUDA_HOME=/home/lwx/.conda/envs/TCR
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TORCH_CUDA_ARCH_LIST=7.0 MAX_JOBS=4 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 PYTHONPATH=/home/lwx
out=V100/query_optimization/20261011_prefetch
python - <<'PY'
import json
from pathlib import Path
p=Path('V100/query_optimization/20261011_prefetch')
for name in ['CORRECTNESS','MEMCHECK','RACECHECK','SYNCCHECK']:
 assert json.loads((p/f'{name}.json').read_text())['status']=='passed'
for name in ['MEMCHECK','SYNCCHECK']:
 assert 'ERROR SUMMARY: 0 errors' in (p/f'{name}.log').read_text()
assert 'RACECHECK SUMMARY: 0 hazards' in (p/'RACECHECK.log').read_text()
PY
python baseline/benchmark_query_round9.py --dataset LAION --output "$out/LAION.json" > "$out/LAION.log" 2>&1
