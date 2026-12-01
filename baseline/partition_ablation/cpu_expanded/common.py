import hashlib
import json
import os
from pathlib import Path
import numpy as np

ROOT = Path('/home/lwx')
RUN = ROOT/'V100/partition_ablation/20261201_cpu_expanded_v1'
CACHE = ROOT/'.cache/partition_ablation/20261201_cpu_expanded_v1'
VENDOR = ROOT/'.cache/partition_ablation/vendor'
BK = VENDOR/'Balanced_k-Means_Revisited/SoftBKmeans'
FAISS_SOURCE = VENDOR/'faiss_clustering_ee640eef.py'
LIB = CACHE/'librevisited.so'
SCANN_PY = ROOT/'.conda/envs/cuvs_env/bin/python'
FAISS_PY = ROOT/'.venvs/semdedup_sift_20261111/bin/python'
METHODS = ['ordinary', 'spherical', 'avq', 'faiss_penalty', 'revisited']
BUDGETS = [8,12,16,20,24,28,32,40,48,56,64,80,96,112,128,160,192,224,256,320,384,448,512,768,1024]

def dump(path, data):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n'); temp.replace(path)

def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

def affinity():
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:8])

def load_data(ds):
    base = ROOT/f'.cache/index_build_comparison/20261118_formal_v1/{ds}/base.fbin'
    qr = '20261124_quantization_sift_v1' if ds=='SIFT' else '20261124_quantization_v1'
    query = ROOT/f'.cache/rabitq_comparison/{qr}/query_pairs.npy'
    gtfile = ROOT/f'.cache/anns_confirmed/{ds}_cosine_gt.npz'
    shape = tuple(np.fromfile(base, '<i4', count=2)); assert shape == (1000000,128 if ds=='SIFT' else 200)
    x=np.fromfile(base,'<f4',offset=8).reshape(shape);q=np.load(query)
    z=np.load(gtfile);meta=json.loads(str(z['metadata']))
    assert sha(x)==meta['base_sha256'] and sha(q)==meta['query_sha256']
    assert q.shape==(10000,shape[1]) and np.isfinite(x).all()
    assert np.max(np.abs(np.linalg.norm(x,axis=1)-1))<2e-6
    return x,q,z['neighbors'],dict(base=str(base),query=str(query),gt=str(gtfile),
                                  base_sha256=sha(x),query_sha256=sha(q))

def partfile(ds, method):
    if ds=='T2I' and method in ('ordinary','spherical','avq'):
        return ROOT/f'.cache/partition_ablation/20261201_cpu_t2i_v1/{method}/partition.npz'
    if method.startswith('gpu_'):
        return ROOT/f'.cache/partition_ablation/20261201_t2i_v1/{method[4:]}_0.npz'
    return CACHE/ds/method/'partition.npz'
