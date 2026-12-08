import csv
import hashlib
import json
import os
import time
from pathlib import Path

ROOT = Path('/home/lwx')
HERE = Path(__file__).resolve().parent
OUT = ROOT / 'V100/stpq/fixed_cuvs_partition_ablation'
CACHE = ROOT / '.cache/stpq/fixed_cuvs_partition_ablation'
TCS = [4,8,16,24,32,48,64,96,128,256,512,1024,2000]
CONFIG = {'LAION': (512,256,128,32), 'COHERE': (768,192,128,32), 'GIST': (960,160,64,16)}
METHODS = ['ours','fp16','rabitq_individual','rabitq_fast']
NAMES = {'ours':'Ours','fp16':'Full FP16 (No Quantization, K-tiled)',
         'rabitq_individual':'cuVS IVF-RaBitQ (individual)', 'rabitq_fast':'cuVS IVF-RaBitQ (fast)'}

def dump(path, obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False,default=str)+'\n');tmp.replace(path)

def csv_write(path, rows):
    if not rows:return
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open('w') as f:
        w=csv.DictWriter(f,keys);w.writeheader();w.writerows(rows)

def file_sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8<<20),b''):h.update(block)
    return h.hexdigest()

def array_sha(x):
    import numpy as np
    return hashlib.sha256(np.ascontiguousarray(x).view(np.uint8)).hexdigest()

def input_dir(ds):
    return ROOT/'.cache/e2e_final'/('stage2_text' if ds=='COHERE' else 'stage2_local')/'input'/ds

def batches(ds):return [1000] if ds=='GIST' else [1000,10000]

def configure():
    import torch
    torch.set_num_threads(8);torch.manual_seed(100)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False

def clean():
    import gc,torch
    gc.collect();torch.cuda.empty_cache();torch.cuda.synchronize()

def timing(fn):
    import torch
    for _ in range(2):fn()
    torch.cuda.synchronize();times=[]
    for _ in range(3):
        t=time.perf_counter()
        for _ in range(3):fn()
        torch.cuda.synchronize();times.append((time.perf_counter()-t)/3)
    return times

def recall(ids,gt):
    import numpy as np
    return float(np.any(ids[:,:,None]==gt[:,None,:10],axis=2).mean())

def tensor_inventory(index):
    import torch
    seen=set();out={}
    for k,v in index.items():
        if isinstance(v,torch.Tensor) and v.is_cuda:
            s=v.untyped_storage();key=s.data_ptr()
            if key not in seen:out[k]=s.nbytes();seen.add(key)
    return out
