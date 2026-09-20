"""Approved one-iteration LAION diagnosis; excluded from formal build timing."""
import json
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
import scann_indexing as ref
from baseline.index_build_kernels.optimized import Builder, load_extension

torch.set_num_threads(8)
torch.backends.cuda.matmul.allow_tf32=False
load_extension()
x=torch.from_numpy(np.load('.cache/anns_confirmed/LAION/run_20260914_final/base.npy')).cuda()
torch.manual_seed(100)
c=x[torch.randperm(len(x))[:2000]]
eta=ref.compute_eta(x,.1)
def timed(fn):
    torch.cuda.synchronize(); start=time.perf_counter()
    out=fn(); torch.cuda.synchronize()
    return out,time.perf_counter()-start
(labels,losses), assignment=timed(lambda:ref.compute_anisotropic_loss_batch_optim_chunked(x,c,.1,eta))
updated,update=timed(lambda:ref.update_cluster_centers(x,labels,2000,c.clone(),.1,eta))
rows=[dict(backend='reference',assignment_s=assignment,update_s=update)]
print(rows[-1],flush=True)
for mode,bs,ct,sb in [('compatible',1000,500,64),('batched',8192,512,64),('batched',8192,2000,64),('batched',16384,2000,128)]:
    builder,prep=timed(lambda:Builder(x,eta,bs,ct,mode,sb))
    (ll,vv),a=timed(lambda:builder.assign(c))
    cc,u=timed(lambda:builder.update(labels,c.clone()))
    rows.append(dict(backend=mode,batch_size=bs,cluster_tile=ct,solve_batch=sb,prepare_s=prep,
        assignment_s=a,update_s=u,label_mismatches=int((labels!=ll).sum()),
        loss_max_error=float((losses-vv).abs().max()),centers_equal=bool(torch.equal(cc,updated)),
        center_max_error=float((cc-updated).abs().max())))
    print(rows[-1],flush=True)
out=Path(sys.argv[1]);out.parent.mkdir(parents=True,exist_ok=True)
with out.open('x') as f:json.dump(dict(note='First-iteration diagnosis, not formal build timings',rows=rows),f,indent=2)
