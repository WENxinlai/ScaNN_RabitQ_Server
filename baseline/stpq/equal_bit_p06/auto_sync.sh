#!/usr/bin/env bash
set -euo pipefail
cd /home/lwx
exec /home/lwx/.conda/envs/TCR/bin/python - <<'PY'
"""Wait for the audited run, then commit only its two new directories and push."""
import datetime
import json
import subprocess
import time
from pathlib import Path
from baseline.stpq.equal_bit_p06.common import ROOT,OUT,CACHE,HERE,file_sha,dump,protected

CACHE.mkdir(parents=True,exist_ok=True)
state_path=CACHE/'SYNC_STATUS.json'
state={'status':'waiting_for_audit','started_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}
dump(state_path,state)
try:
    while True:
        a=json.loads((OUT/'AUDIT.json').read_text())
        if a['status']=='pass':break
        if a['status'].startswith('failed') or a['status']=='paused_allocator_limit':raise RuntimeError('Experiment failed or resource-limited; automatic commit/push is blocked')
        time.sleep(15)
    for name,sha in a['source_hashes'].items():assert file_sha(ROOT/name)==sha,name
    for name,sha in a['output_hashes'].items():assert file_sha(OUT/name)==sha,name
    assert protected()==a['protected_before'] and a['protected_unchanged']
    assert a['results']['grid_records']==159 and a['results']['total_records']==171
    assert a['preserved_results_unchanged']
    assert subprocess.check_output(['git','branch','--show-current'],text=True).strip()=='main'
    paths=['baseline/stpq/equal_bit_p06','V100/stpq/equal_bit_p06']
    a['delivery_checks']={'status':'pass','source_and_output_hashes_verified':True,
        'auto_sync_source_sha256':file_sha(HERE/'auto_sync.sh'),'only_task_paths_committed':paths}
    dump(OUT/'AUDIT.json',a)
    subprocess.run(['git','add','--',*paths],check=True,capture_output=True,text=True)
    check=subprocess.run(['git','diff','--cached','--check','--',*paths],capture_output=True,text=True)
    assert check.returncode==0,check.stdout[:4000]
    names=subprocess.check_output(['git','diff','--cached','--name-only','--',*paths],text=True).splitlines()
    assert names and all(n.startswith(tuple(p+'/' for p in paths)) for n in names)
    assert not any('.cache/' in n or '__pycache__' in n or n.endswith(('.pt','.npy','.npz','.pyc','.pdf')) for n in names)
    result=subprocess.run(['git','commit','--only','-m','Add audited P0.6 equal-storage LS quantization and beta validation',
        '-m','Implement packed 2-10-bit LS segment quantization, center-residual beta, fixed-grid ablations and confirmed-budget offline recall checks. No QPS, CUDA, production or historical result changes.',
        '-m','Validation: CPU/GPU bitstream and scalar quantizer oracles, beta identity, orthogonality, complete input/partition/pair/PCA SHA-256, resident inventories, raw SSE aggregation, strict Pareto checks and protected-file hashes. Preserve LAION and resource-interruption evidence. Pure quantization uses the user-authorized memory guard; recall checks run only on idle V100s.',
        '--',*paths],capture_output=True,text=True)
    assert result.returncode==0,result.stderr[:4000]
    state.update(status='committed',commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())
    dump(state_path,state)
    pushed=subprocess.run(['git','push','origin','main'],capture_output=True,text=True)
    state.update(status='pushed' if pushed.returncode==0 else 'committed_not_pushed',push_returncode=pushed.returncode,
        push_output=(pushed.stdout+pushed.stderr)[-4000:],finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    dump(state_path,state);print(json.dumps(state),flush=True)
except BaseException as exc:
    state.update(status='blocked',error=str(exc),finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    dump(state_path,state);raise
PY
