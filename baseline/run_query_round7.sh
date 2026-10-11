#!/usr/bin/env bash
set -euo pipefail
cd /home/lwx
export CUDA_VISIBLE_DEVICES="${1:-5}"
export CUDA_HOME=/home/lwx/.conda/envs/TCR
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TORCH_CUDA_ARCH_LIST=7.0 MAX_JOBS=4 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 PYTHONPATH=/home/lwx
out=V100/query_optimization/20261011_transfer
python - <<'PY'
import hashlib
import json
import os
from pathlib import Path
import subprocess
p=Path('V100/query_optimization/20261011_layout')
for name,digest in json.loads((p/'CORRECTNESS_PROVENANCE.json').read_text())['source_sha256'].items():
    assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==digest,name
for name,count in [('CORRECTNESS',366),('MEMCHECK',366),('RACECHECK',75),('SYNCCHECK',75)]:
    r=json.loads((p/f'{name}.json').read_text());assert r['status']=='passed' and r['count']==count
for name in ['MEMCHECK','SYNCCHECK']:
    assert 'ERROR SUMMARY: 0 errors' in (p/f'{name}.log').read_text()
assert 'RACECHECK SUMMARY: 0 hazards' in (p/'RACECHECK.log').read_text()
uuid=subprocess.check_output(['nvidia-smi','-i',os.environ['CUDA_VISIBLE_DEVICES'],'--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
assert not any(line.startswith(uuid+',') for line in apps.splitlines()),apps
out=Path('V100/query_optimization/20261011_transfer')
assert not any((out/f'{name}.json').exists() for name in ['CONTEXT_CORRECTNESS','CONTEXT_MEMCHECK','LAION','SIFT']), 'Preserve existing run; choose explicit recovery path'
PY
python baseline/test_query_layout_context.py --output "$out/CONTEXT_CORRECTNESS.json" > "$out/CONTEXT_CORRECTNESS.log" 2>&1
compute-sanitizer --tool memcheck --error-exitcode 7 python baseline/test_query_layout_context.py --output "$out/CONTEXT_MEMCHECK.json" > "$out/CONTEXT_MEMCHECK.log" 2>&1
python baseline/benchmark_query_round7.py --dataset LAION --output "$out/LAION.json" > "$out/LAION.log" 2>&1
python baseline/benchmark_query_round7.py --dataset SIFT --output "$out/SIFT.json" > "$out/SIFT.log" 2>&1
