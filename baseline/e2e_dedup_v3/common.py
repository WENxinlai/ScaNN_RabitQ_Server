import csv
import json
import os
from pathlib import Path
import numpy as np
from baseline.e2e_dedup.common import dump, csv_write
from baseline.stpq.fixed_cuvs_partition.common import file_sha, array_sha, tensor_inventory

ROOT=Path('/home/lwx'); HERE=ROOT/'baseline/e2e_dedup_v3'; OUT=ROOT/'V100/e2e_dedup_v3'; CACHE=ROOT/'.cache/e2e_dedup_v3'
GPU='GPU-952b1de7-77f8-dae7-f999-e528d88879b8'
TCS=[1,2,4,8,16,24,32,48,64,96,128,256,512,1024,2000]
RS=dict(LAION=[32,64,128,256],COHERE=[32,64,128],GIST=[16,32,64,128])
LK=dict(LAION=32,COHERE=32,GIST=16)
KS=[8000,4000,2000,1000,500,250,125,64,32,16,8,4,2,1]
EF=[1,2,4,8,16,32,64,100,128,256,512]; KI=[1,4,16,32,64,100,128,256]
OLD_EF=[1,2,4,8,16,32,64,100]
SPECS=dict(LAION=([128,128,256],[10,8,7]),COHERE=([192,192,384],[16,8,4]),GIST=([160,448,352],[16,8,4]))
CAP=dict(LAION=518.811,COHERE=771.110,GIST=956.9364)

def data_spec(ds):
    return ([1000] if ds=='GIST' else [1000,10000]), ([.9] if ds=='LAION' else ([.9,.95] if ds=='GIST' else json.loads((OUT/'preflight/THRESHOLD_LOCK.json').read_text())['taus']))

def configure(gpu=True):
    os.sched_setaffinity(0,set(range(16,24)))
    if gpu:
        from baseline.stpq.fixed_cuvs_partition.common import configure as fn
        fn()

def load(ds):
    from baseline.stpq.pure_quant_comparison.common import inputs
    x,q,gt=inputs(ds)
    p=(OUT if ds=='COHERE' else ROOT/'V100/e2e_dedup')/'preflight'/f'{ds}_GT_MAX_SCORES.csv'
    scores=np.array([float(r['cosine_fp64']) for r in csv.DictReader(p.open())])
    assert len(scores)==len(q)
    return x,np.array(q),scores,dict(base=array_sha(x),query=array_sha(q),gt=array_sha(gt),dedup_gt_file=file_sha(p))

def protected():
    from baseline.stpq.p2a_validation.common import protected as previous
    result=previous()
    for directory in ['baseline/e2e_dedup','baseline/dedup_extensions','baseline/stpq/p2a_validation','V100/e2e_dedup','V100/stpq/p2a_validation']:
        for p in (ROOT/directory).rglob('*'):
            if p.is_file() and '__pycache__' not in p.parts: result[str(p.relative_to(ROOT))]=file_sha(p)
    return result

def sources():
    return {str(p.relative_to(ROOT)):file_sha(p) for p in HERE.iterdir() if p.suffix in ('.py','.cu','.md','.sh')}
