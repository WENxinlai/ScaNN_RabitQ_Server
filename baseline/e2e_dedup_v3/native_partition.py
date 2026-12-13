import ctypes as ct
import json
import subprocess
import time
import torch
from .common import *

def compile_bridge():
    CACHE.mkdir(parents=True,exist_ok=True)
    binary=CACHE/'libpartition.so'
    if binary.exists():return binary
    command=json.loads((ROOT/'V100/stpq/fixed_cuvs_partition_ablation/setup/BUILD_COMMAND.json').read_text())['command']
    cmd=[]
    for a in command:
        if a.endswith('.cu'):continue
        if a.endswith('/libfixed.so'):a=str(binary)
        cmd.append(a)
    cmd.insert(cmd.index('-o'),str(HERE/'partition_bridge.cu'))
    dump(OUT/'setup/PARTITION_COMPILE.json',dict(command=cmd,source_sha256=file_sha(HERE/'partition_bridge.cu')))
    subprocess.run(cmd,check=True)
    return binary

@torch.no_grad()
def partition(x,ds):
    approval=json.loads((OUT/'setup/PARTITION_POLICY_APPROVAL.json').read_text())
    assert approval['policy']=='fresh_native_default_partition' and approval['explicit_user_confirmation']
    lib=ct.CDLL(str(compile_bridge())); p=ct.c_void_p; i=ct.c_int64
    lib.partition_fit.argtypes=[p,i,i,i,p,p,p];lib.partition_error.restype=ct.c_char_p
    c=torch.empty((2000,x.shape[1]),device='cuda'); l=torch.empty(len(x),device='cuda',dtype=torch.uint32)
    torch.cuda.synchronize();start=time.perf_counter()
    status=lib.partition_fit(x.data_ptr(),len(x),x.shape[1],2000,c.data_ptr(),l.data_ptr(),torch.cuda.current_stream().cuda_stream)
    if status:raise RuntimeError(lib.partition_error().decode())
    torch.cuda.synchronize();elapsed=time.perf_counter()-start
    hashes=dict(centers_sha256=array_sha(c.cpu().numpy()),labels_sha256=array_sha(l.cpu().numpy()))
    ref=json.loads((ROOT/'V100/stpq/fixed_cuvs_partition_ablation/partition'/ds/'RESULT.json').read_text())
    equal=hashes['centers_sha256']==ref['centers_sha'] and hashes['labels_sha256']==ref['labels_sha']
    # Native repeated builds are not identical either (see preserved diagnostic).
    # Check actual assignments, then freeze THIS fresh partition for the complete grid.
    sample=torch.from_numpy(np.random.default_rng(100).choice(len(x),2048,replace=False)).cuda()
    xx=x[sample].double(); cc=c.double(); loss=cc.square().sum(1)[None]-2*xx@cc.T
    excess=float((loss.gather(1,l.long()[sample,None]).squeeze(1)-loss.min(1).values).max())
    assert bool(torch.isfinite(c).all()) and int(l.long().min())>=0 and int(l.long().max())<2000 and excess<1e-5
    return c,l.long(),dict(partition_s=elapsed,**hashes,historical_partition_identical=equal,native_default_fit_predict=True,
        assignment_fp64_max_excess=excess,assignment_audit_rows=2048,seed=137,n_iters=20,max_train_points_per_cluster=256,
        boundary='GPU base to centers+labels; includes training sampling, fit, final assignment; excludes RaBitQ encoding',binary_sha256=file_sha(CACHE/'libpartition.so'))
