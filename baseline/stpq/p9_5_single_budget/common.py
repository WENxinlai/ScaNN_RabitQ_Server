from pathlib import Path
import hashlib, json, csv, os, time, sys
from baseline.stpq.p5_lite.common import (ROOT, DATASETS, read, dump, ah, sha, sync_time, csv_write, np)
from baseline.stpq.p8_5_transfer import core as old
from . import smq

CODE=Path(__file__).resolve().parent
RUN=os.environ.get('P95_RUN','run_20261229_01')
V=ROOT/'V100/stpq'
OUT=V/'p9_5_single_budget'/RUN
CACHE=Path('/tmp/lwx_p95_'+RUN[4:])
FE=V/'final_evidence/run_20261227_01'
P9=V/'p9_quant_baselines/run_20261228_01'
CORE=DATASETS[:4]
def table(p):
    with p.open() as f:return list(csv.DictReader(f))
def write(name,rows):
    csv_write(OUT/(name+'.csv'),rows)
def path(k):return OUT/(k+'.json')
def locked(k):
    f=path(k)
    assert sha(f)==f.with_suffix('.sha256').read_text().strip(),f
    return read(f)
def seal(k,obj):
    f=path(k)
    if f.exists():
        raise FileExistsError(f)
    dump(f,obj)
    f.with_suffix('.sha256').write_text(sha(f)+'\n')
def ready(k):
    if not path(k).exists():return False
    locked(k)
    return True
def hashobj(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,default=lambda a:a.item(),allow_nan=False).encode()).hexdigest()
def clean(i):
    return smq.workload(i['meta'],i['targets'],i['batch'],i['R'],i['L'],i['mode'])
def cfg(d):
    raw=old.locked(d+'/INPUT')
    assert sha(old.path(d+'/INPUT'))==locked('LOCK')['inputs'][d]['input']
    return raw['input'],raw['fold'],smq.model()
def hist(d,j):
    return next(x for x in old.locked(d+'/BUILD_'+str(j))['rows'] if x['path']=='P')
def sourcefiles():
    return {str(p.relative_to(ROOT)):sha(p) for p in [CODE/'smq.py',CODE/'model.json',
        old.CODE/'worker.py',old.CODE/'review.py',old.CODE/'stream.py',
        *(CODE.parent/k for k in ['p7_5_auto_split/rules.py','p7_6_budget/selector.py','p7_6_budget/prefix.py',
         'p7_auto_split/model.py','p7_auto_split/engine.py','p4_mode_a/api.py','p6_3bc_fused/backend.py',
         'final_evidence/measure.py','p8_system/dedup.py','p9_quant_baselines/accuracy.py']),
        ROOT/'.cache/stpq/p7_auto_split/run_20261223_01/encoder.so']}
