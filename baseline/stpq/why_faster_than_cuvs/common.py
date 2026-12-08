"""Approved attribution experiment; all prior experiment artifacts are read-only."""
from baseline.stpq.fixed_cuvs_partition.common import *
PREV=OUT
PART_CACHE=CACHE
HERE=ROOT/'baseline/stpq/why_faster_than_cuvs'
OUT=ROOT/'V100/stpq/why_faster_than_cuvs'
CACHE=ROOT/'.cache/stpq/why_faster_than_cuvs'
BATCHES=[1,16,64,256,1000,10000]
FIXED={'LAION':32,'COHERE':96,'GIST':64}
METHODS=['ours','unfused','fp16','rabitq_individual','rabitq_fast']
NAMES={'ours':'Ours (Cluster-Centric + STPQ)','unfused':'STPQ (Unfused Merge + Rerank)',
       'fp16':'Cluster-Centric (No Quantization)','rabitq_individual':'cuVS IVF-RaBitQ (individual)',
       'rabitq_fast':'cuVS IVF-RaBitQ (fast)'}
COLORS={'ours':'#0072B2','unfused':'#009E73','fp16':'#E69F00','rabitq_individual':'#D55E00','rabitq_fast':'#CC79A7'}

def verify_partition(ds):
    import numpy as np
    p=np.load(PART_CACHE/ds/'partition.npz')
    old=json.loads((PREV/'partition'/ds/'RESULT.json').read_text())
    hashes={k+'_sha':array_sha(p[k]) for k in ('centers','labels')}
    assert all(v==old[k] for k,v in hashes.items())
    return p,hashes

def target(points,ds):
    t=.90 if ds=='GIST' else .95
    valid=[p for p in points if p['recall']>=t]
    return max(valid,key=lambda p:p['qps']) if valid else None
