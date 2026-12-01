import hashlib
import json
from pathlib import Path
import numpy as np

ROOT=Path('/home/lwx')
RUN=ROOT/'V100/partition_ablation/20261201_t2i_v1'
CACHE=ROOT/'.cache/partition_ablation/20261201_t2i_v1'
BASE=ROOT/'.cache/index_build_comparison/20261118_formal_v1/T2I/base.fbin'
QUERY=ROOT/'.cache/rabitq_comparison/20261124_quantization_v1/query_pairs.npy'
GT=ROOT/'.cache/anns_confirmed/T2I_cosine_gt.npz'


def dump(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)


def sha(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def load_data():
    shape=tuple(np.fromfile(BASE,dtype='<i4',count=2));assert shape==(1000000,200),shape
    x=np.fromfile(BASE,dtype='<f4',offset=8).reshape(shape)
    q=np.load(QUERY);gt=np.load(GT)
    meta=json.loads(str(gt['metadata']))
    assert sha(x)==meta['base_sha256'] and sha(q)==meta['query_sha256']
    assert np.max(np.abs(np.linalg.norm(x,axis=1)-1))<2e-6
    initial_ids=np.random.default_rng(100).choice(len(x),2000,replace=False)
    return x,q,gt['neighbors'],initial_ids,dict(base=str(BASE),query=str(QUERY),gt=str(GT),
        base_sha256=sha(x),query_sha256=sha(q),initial_ids_sha256=sha(initial_ids),
        initial_centers_sha256=sha(x[initial_ids]),initial_rng='numpy.default_rng(100).choice without replacement')
