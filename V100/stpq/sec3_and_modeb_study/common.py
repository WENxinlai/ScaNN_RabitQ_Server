from pathlib import Path
import csv
import json
import numpy as np
from baseline.stpq.fixed_cuvs_partition.common import file_sha,array_sha,dump,configure

ROOT=Path('/home/lwx');OUT=Path(__file__).resolve().parent;CACHE=OUT/'cache'
DATASETS=['LAION','COHERE','GIST']
BUDGET={'LAION':(32,256,32),'COHERE':(96,128,32),'GIST':(64,64,16)}
INPUT={ds:ROOT/'.cache/e2e_final'/('stage2_text' if ds=='COHERE' else 'stage2_local')/'input'/ds for ds in DATASETS}
SPHERICAL=ROOT/'.cache/e2e_dedup_v3'
GPU='GPU-022330b5-aa0d-d332-e9b9-37000c182b19'
PYTHON=ROOT/'.conda/envs/TCR/bin/python'

def csv_write(path,rows):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,keys,lineterminator='\n');w.writeheader();w.writerows(rows)

def protected():
    roots=['baseline/stpq/tri_tier_v3','baseline/stpq/decoupled_sc_v3','baseline/stpq/equal_bit_p06',
           'baseline/stpq/equal_bit_p06b','baseline/stpq/template_ablation','baseline/stpq/p2a_validation',
           'V100/stpq/equal_bit_p06','V100/stpq/equal_bit_p06b','V100/stpq/p2a_validation',
           'V100/stpq/p1a_tri_tier_gpu','V100/stpq/p1b_laion_sc_gpu','V100/stpq/template_ablation',
           'V100/e2e_dedup_v3','V100/spherical_cuda_p3b']
    files=[ROOT/n for n in ['scann_indexing.py','gemini_quantize.py','integration_copy.py']]
    for folder in roots:files.extend(p for p in (ROOT/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.lock')
    return {str(p.relative_to(ROOT)):file_sha(p) for p in sorted(set(files))}

def load_base(path):
    path=Path(path)
    if path.suffix=='.npy':return np.load(path,mmap_mode='r',allow_pickle=False)
    if path.suffix=='.fbin':
        n,d=np.fromfile(path,np.int32,count=2);assert path.stat().st_size==8+int(n)*int(d)*4
        return np.memmap(path,np.float32,mode='r',offset=8,shape=(int(n),int(d)))
    raise ValueError(path)

def sphere_partition(ds):
    path=SPHERICAL/ds/'spherical/partition.npz';a=np.load(path)
    ref=ROOT/'V100/e2e_dedup_v3/runs'/f'{ds}_ours_spherical'/'BUILD.json';j=json.loads(ref.read_text())
    for k in ['centers','labels']:assert array_sha(a[k])==j[k+'_sha256']
    return a['centers'],a['labels'],dict(path=str(path),source=str(ref),source_sha256=file_sha(ref),centers_sha256=array_sha(a['centers']),labels_sha256=array_sha(a['labels']),metadata=j['partition_metadata'])
