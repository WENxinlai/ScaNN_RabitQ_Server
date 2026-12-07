import csv
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np

ROOT = Path('/home/lwx')
OUT = ROOT/'V100/e2e_dedup'
CACHE = ROOT/'.cache/e2e_dedup'
GPU = 'GPU-e6b436bb-a0cb-728d-ac48-6872928ab120'
TCS = [1,2,4,8,16,24,32,48,64,96,128,256,512,1024,2000]
KS = [8000,4000,2000,1000,500,250,125,64,32,16,8,4,2,1]
EF = [1,2,4,8,16,32,64,100]
DATA = dict(LAION=dict(batches=[100,1000,10000],taus=[.85,.90]),
            SIFT=dict(batches=[100,1000,10000],taus=[.95]),
            GIST=dict(batches=[100,1000],taus=[.90,.95]))


def dump(path, obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False,default=str)+'\n');tmp.replace(path)


def csv_write(path, rows):
    if not rows:return
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    with tmp.open('w',newline='') as f:
        writer=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)),lineterminator='\n')
        writer.writeheader();writer.writerows(rows)
    tmp.replace(path)


def load(ds):
    folder=ROOT/'.cache/e2e_final/stage2_local/input'/ds
    x=np.load(folder/'base.npy',mmap_mode='r')
    q=np.load(folder/'query.npy')
    with (OUT/'preflight'/f'{ds}_GT_MAX_SCORES.csv').open() as f:
        scores=np.array([float(r['cosine_fp64']) for r in csv.DictReader(f)])
    assert len(scores)==len(q)
    return x,q,scores,json.loads((folder/'MANIFEST.json').read_text())


def configure(gpu=True):
    os.sched_setaffinity(0,set(range(8,16)))
    if gpu:
        import torch
        torch.set_num_threads(8);torch.manual_seed(100)
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False


def exact_witness_scores(base,q,ids):
    ids=np.asarray(ids,dtype=np.int64)
    valid=(ids>=0)&(ids<len(base));safe=np.where(valid,ids,0)
    x=np.asarray(base[safe],dtype=np.float64);qq=np.asarray(q,dtype=np.float64)
    den=np.linalg.norm(x,axis=-1)*np.linalg.norm(qq,axis=-1)
    dot=np.einsum('ij,ij->i',x,qq)
    scores=np.divide(dot,den,out=np.zeros_like(dot),where=den>0)
    return np.where(valid,scores,-np.inf)


def source_snapshot():
    folders=[ROOT/'baseline'/p for p in ('e2e_dedup','stpq','dedup_extensions','incremental_dedup',
        'partition_opt','index_build_kernels','query_kernels')]
    files=[p for d in folders for p in d.rglob('*') if p.suffix in ('.py','.cu','.cpp','.sh')]
    files += [ROOT/p for p in ('scann_indexing.py','gemini_quantize.py','integration_copy.py')]
    return {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
