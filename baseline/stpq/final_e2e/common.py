import csv, gc, hashlib, json, os, time
from pathlib import Path
ROOT=Path('/home/lwx')
SCOPE=os.getenv('FINAL_E2E_SCOPE','stage2_local')
assert SCOPE in ('stage2_local','stage2_text','five_dataset_summary')
OUT=ROOT/'V100/e2e_final'/SCOPE
CACHE=ROOT/'.cache/e2e_final'/SCOPE
TCS=[4,8,16,24,32,48,64,96,128,256,512,1024,2000]
DATASETS=['COHERE','OPENAI'] if SCOPE=='stage2_text' else ['SIFT','LAION','GIST']
if SCOPE=='five_dataset_summary':DATASETS+=['COHERE','OPENAI']
DIMS=dict(SIFT=128,LAION=512,GIST=960,COHERE=768,OPENAI=1536)
METHODS=['ordinary','spherical_f1','spherical_f05','cg3','balanced','emeans','faiss_f1','faiss_f05']
def dump(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(obj,indent=2,allow_nan=False,default=str)+'\n');tmp.replace(path)
def csv_write(path,rows):
    if not rows:return
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w') as f:
        w=csv.DictWriter(f,keys,lineterminator="\n");w.writeheader();w.writerows(rows)
def configure():
    import torch
    torch.set_num_threads(8);torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
    torch.manual_seed(100)
    provenance()
def provenance():
    import sys, subprocess
    files=[ROOT/f for f in ['scann_indexing.py','gemini_quantize.py','integration_copy.py','baseline/partition_opt/trainer.py','baseline/partition_opt/solvers.py','baseline/index_build_kernels/optimized.py','baseline/index_build_kernels/ops.cu']]
    files+=list((ROOT/'baseline/stpq').glob('*.cu'))+[ROOT/'baseline/stpq/cuda_v2.py']
    files+=list((ROOT/'baseline/stpq/final_e2e').glob('*.py'))+list((ROOT/'baseline/stpq/final_e2e').glob('*.cu'))
    hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    dump(OUT/'setup/workers'/f'{os.getpid()}.json',dict(pid=os.getpid(),argv=sys.argv,python=sys.executable,gpu=os.getenv('CUDA_VISIBLE_DEVICES'),cpu_affinity=sorted(os.sched_getaffinity(0)),source_hashes=hashes,time=time.time()))
def load(ds):
    if ds in ("COHERE","OPENAI"):
        import numpy as np
        folder=ROOT/".cache/e2e_final/stage1"/ds
        manifest=json.loads((folder/"SPLIT.json").read_text())
        manifest.update(source_folder=str(folder),query_split="test",validation_used_for_frozen_parameters=True)
        return np.load(folder/"base.npy",mmap_mode="r"),np.load(folder/"test.npy"),np.load(folder/"test_gt.npz")["ids"],None,None,manifest
    from baseline.stpq.bench_cuda_v2 import load_data
    return load_data(ds)
def batches(ds):return [1000] if ds=='GIST' else [1000,10000]
def resident(idx):
    import torch
    seen=set();rows={}
    for key,val in idx.items():
        if isinstance(val,torch.Tensor) and val.is_cuda:
            ident=(val.untyped_storage().data_ptr(),val.untyped_storage().nbytes())
            if ident not in seen:rows[key]=ident[1];seen.add(ident)
    return rows
def sha(a):
    import numpy as np
    return hashlib.sha256(np.ascontiguousarray(a).view(np.uint8)).hexdigest()
def clean():
    import torch
    gc.collect();torch.cuda.empty_cache();torch.cuda.synchronize()
def timing(fn):
    import torch
    for _ in range(2):fn()
    torch.cuda.synchronize();ts=[]
    for _ in range(3):
        t=time.perf_counter()
        for _ in range(3):fn()
        torch.cuda.synchronize();ts.append((time.perf_counter()-t)/3)
    return ts
def recall(ids,gt):
    import numpy as np
    return float(np.mean(np.any(ids[:,:,None]==gt[:,None,:],axis=2)))
def check_ids(ids,n):
    import numpy as np
    assert ids.ndim==2 and ids.shape[1]==10
    assert ((ids>=0)&(ids<n)).all()
    assert (np.diff(np.sort(ids,axis=1),axis=1)>0).all()
