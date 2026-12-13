"""Untimed FP64 partition checks and a shared frozen Full FP16 scanner."""
import numpy as np
import torch
from baseline.stpq.fixed_cuvs_partition import ours
from .common import TC,array_sha


@torch.no_grad()
def evaluate(x,q,gt,result,ds):
    c,l,order,offsets=[result[key] for key in ['centers','labels','order','offsets']]
    assert torch.isfinite(c).all() and l.shape==(len(x),)
    assert int(l.min())>=0 and int(l.max())<len(c)
    assert torch.equal(order.sort().values,torch.arange(len(x),device=x.device))
    assert torch.equal(offsets[1:]-offsets[:-1],torch.bincount(l,minlength=len(c)))
    assert int(offsets[0])==0 and int(offsets[-1])==len(x)
    assert bool((l[order][1:]>=l[order][:-1]).all())
    assert float((c.norm(dim=1)-1).abs().max())<1e-5
    objective=torch.zeros((),device=x.device,dtype=torch.float64)
    for lo in range(0,len(x),8192):
        xx=x[lo:lo+8192].double();cc=c[l[lo:lo+8192]].double()
        objective+=((xx*cc).sum(1)/(xx.norm(dim=1)*cc.norm(dim=1)).clamp_min(1e-300)).sum()
    sample=np.random.default_rng(100).choice(len(x),2048,replace=False)
    xx=x[sample].double();cc=c.double();sim=(xx@cc.T)/(xx.norm(dim=1)[:,None]*cc.norm(dim=1)[None]).clamp_min(1e-300)
    excess=sim.max(1).values-sim.gather(1,l[sample,None]).squeeze(1)
    # Same unquantized FP16 vectors, FP32 L2 routing and K-tiled kernel for all partitions.
    idx,_=ours.build(x,c,l,0,fp16=True)
    qq=torch.from_numpy(np.array(q,copy=True)).to(x.device)
    ids,_,_=ours.search(idx,qq,TC[ds],128,32,fp16=True)
    gg=torch.from_numpy(np.asarray(gt[:,:10],dtype=np.int64).copy()).to(x.device)
    recall=int((ids[:,:,None]==gg[:,None,:]).any(2).sum())/(len(q)*10)
    return dict(objective_fp64=float(objective)/len(x),recall10=recall,
        assignment_fp64_max_excess=float(excess.max()),assignment_fp64_mean_excess=float(excess.mean()),
        assignment_sample_count=len(sample),assignment_sample_sha256=array_sha(sample),
        centers_sha256=array_sha(c.cpu().numpy()),labels_sha256=array_sha(l.cpu().numpy()),
        initial_ids_sha256=array_sha(np.asarray(result['metadata']['initial_ids'],dtype=np.int64)),
        center_norm_max_error=float((c.norm(dim=1)-1).abs().max()),csr_valid=True,
        top_c=TC[ds],queries=len(q),zero_vectors=int((x.square().sum(1)==0).sum()),
        query_kernel='fixed_cuvs_partition.ours Full FP16 K-tiled; FP32 L2 routing; no STPQ/PQ/RaBitQ')
