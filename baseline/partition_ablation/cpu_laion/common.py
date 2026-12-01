import json
import numpy as np
from baseline.partition_ablation.cpu_expanded.common import (
    ROOT, METHODS, BUDGETS, SCANN_PY, FAISS_PY, dump, digest, sha, affinity)
RUN = ROOT/'V100/partition_ablation/20261201_cpu_laion_v1'
CACHE = ROOT/'.cache/partition_ablation/20261201_cpu_laion_v1'
PREVIOUS = ROOT/'V100/partition_ablation/20261201_cpu_expanded_v1'

def partfile(ds, method):
    assert ds == 'LAION' and method in METHODS
    return CACHE/ds/method/'partition.npz'

def load_data(ds):
    assert ds == 'LAION'
    base = ROOT/'.cache/index_build_comparison/20261118_formal_v1/LAION/base.fbin'
    query = ROOT/'.cache/anns_confirmed/LAION/run_20260914_final/query.npy'
    gtfile = ROOT/'.cache/anns_confirmed/LAION/run_20260914_final/gt.npz'
    shape = tuple(np.fromfile(base, '<i4', count=2))
    assert shape == (1000000, 512)
    x = np.fromfile(base, '<f4', offset=8).reshape(shape)
    q = np.load(query)
    with np.load(gtfile) as z:
        meta = json.loads(str(z['metadata'])); gt = z['neighbors'].copy()
    xs, qs = sha(x), sha(q)
    assert xs == meta['base_sha256'] and qs == meta['query_sha256']
    assert q.shape == (10000,512) and q.dtype == np.float32
    for a in (x,q):
        for start in range(0,len(a),8192):
            chunk=a[start:start+8192]
            assert np.isfinite(chunk).all()
            assert np.max(np.abs(np.linalg.norm(chunk,axis=1)-1)) < 2e-6
    assert gt.shape == (10000,10) and gt.min() >= 0 and gt.max() < len(x)
    assert all(len(set(row)) == 10 for row in gt)
    return x,q,gt,dict(base=str(base),query=str(query),gt=str(gtfile),
        base_sha256=xs,query_sha256=qs,gt_file_sha256=digest(gtfile),
        base_shape=list(x.shape),query_shape=list(q.shape),
        task='ANNS image base / independent text query; not image self-deduplication')
