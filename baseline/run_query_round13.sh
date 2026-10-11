#!/usr/bin/env bash
set -euo pipefail
cd /home/lwx
export CUDA_VISIBLE_DEVICES="${1:-5}" CUDA_HOME=/home/lwx/.conda/envs/TCR
export PATH="$CUDA_HOME/bin:$PATH" LD_LIBRARY_PATH="$CUDA_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TORCH_CUDA_ARCH_LIST=7.0 MAX_JOBS=4 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 PYTHONPATH=/home/lwx
out=V100/query_optimization/20261011_routing_transfer
python - <<'PY'
import json, hashlib
from pathlib import Path
p=Path('V100/query_optimization/20261011_routing_transfer')
for name,count in [('CORRECTNESS',63),('MEMCHECK',63),('RACECHECK',17),('SYNCCHECK',17)]:
 r=json.loads((p/f'{name}.json').read_text());assert r['status']=='passed' and r['count']==count
 for source,digest in r['source_sha256'].items():assert hashlib.sha256(Path(source).read_bytes()).hexdigest()==digest,source
for name in ['MEMCHECK','SYNCCHECK']:assert 'ERROR SUMMARY: 0 errors' in (p/f'{name}.log').read_text()
assert 'RACECHECK SUMMARY: 0 hazards' in (p/'RACECHECK.log').read_text()
PY
for dataset in SIFT LAION T2I; do
 python baseline/benchmark_query_round13.py --dataset "$dataset" --output "$out/$dataset.json" > "$out/$dataset.log" 2>&1
done
