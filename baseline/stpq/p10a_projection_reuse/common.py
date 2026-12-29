from baseline.stpq.p9_5_single_budget import common as ref
from baseline.stpq.p9_5_single_budget.common import (sha,ah,ROOT,read,dump,CORE,hashobj,smq,sync_time,np,csv_write,table)
import os,sys,time,gc,subprocess
from pathlib import Path

CODE=Path(__file__).resolve().parent
OUT=ROOT/'V100/stpq/p10a_projection_reuse/run_20261229_01'
CACHE=Path('/tmp/lwx_p10a_20261229_01')
DSETS=('DBPEDIA','GIST','DEEP256','COHERE')
def path(k):return OUT/(k+'.json')
def seal(k,v):
    p=path(k)
    if p.exists():raise FileExistsError(p)
    dump(p,v);p.with_suffix('.sha256').write_text(sha(p)+'\n')
    return v
def locked(k):
    p=path(k);assert sha(p)==p.with_suffix('.sha256').read_text().strip(),p
    return read(p)
def done(k):
    if not path(k).exists():return False
    locked(k);return True
def write(name,rows):
    if rows:csv_write(OUT/(name+'.csv'),rows)
def init():
    assert ref.locked('LOCK')['code']==ref.sourcefiles()
    files=[OUT/'PROTOCOL.md',OUT/'SNAPSHOTS.csv',ref.path('LOCK'),ref.path('SELECTOR_LOCK'),ref.OUT/'SHA256SUMS',CODE/'reuse.py',
        *(CODE.parent/x for x in ['p6_3a_precision/worker.py','p6_3bc_fused/encoder.cu','p6_3bc_fused/cuda.py','p9_5_single_budget/build.py','p9_5_single_budget/query.py','p9_5_single_budget/dedup.py','p9_quant_baselines/gpu.py'])]
    v=dict(commit='e5e2d1e0fafe736a6f6c92c925c44ba3a5670844',approved=True,
           sha={str(x.relative_to(ROOT)):sha(x) for x in files},datasets=DSETS,
           points=ref.locked('LOCK')['query_points'],seeds=[100,101,102,103,104,100],devices=[6,7])
    if not done('LOCK'):seal('LOCK',v)
    else:assert locked('LOCK')==dict(v,datasets=list(DSETS))
if __name__=='__main__':init()
