"""LAION full-trajectory diagnosis, separate from formal build timings.

At selected iterations compare incremental statistics and center solves with
full FP32 recomputation on the SAME labels. This does not assume two independent
floating-point clustering trajectories must assign the same labels.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from scann_indexing import compute_eta
from baseline.index_build_kernels.incremental import IncrementalBuilder
from baseline.index_build_kernels.optimized import Builder, load_extension


@torch.no_grad()
def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--output',type=Path,required=True)
    a=parser.parse_args(); a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x') as f: json.dump({'status':'starting'},f)
    torch.set_num_threads(8); torch.backends.cuda.matmul.allow_tf32=False
    load_extension()
    x=torch.from_numpy(np.load('.cache/anns_confirmed/LAION/run_20260914_final/base.npy')).cuda()
    torch.manual_seed(100); centers=x[torch.randperm(len(x))[:2000]]
    eta=compute_eta(x,.1)
    builder=IncrementalBuilder(x,eta,16384,2000,'incremental',128)
    reference=Builder(x,eta,16384,2000,'batched',128)
    result=dict(status='running',note='Diagnostic with synchronization and sampled FP32 recomputations; not formal build',
                source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
                    [Path('baseline/index_build_kernels/incremental.py'),Path('baseline/index_build_kernels/optimized.py')]},
                iterations=[])
    def timed(fn):
        torch.cuda.synchronize(); start=time.perf_counter()
        output=fn(); torch.cuda.synchronize()
        return output,time.perf_counter()-start
    for i in range(100):
        (labels,losses),at=timed(lambda:builder.assign(centers))
        old=centers.clone()
        centers,ut=timed(lambda:builder.update(labels,centers))
        shift=float(torch.norm(centers-old,p='fro'))
        row=dict(iteration=i+1,assignment_s=at,update_s=ut,shift=shift,**builder.last_update)
        if i in [0,19,20,39,59,79,99]:
            expected,fulltime=timed(lambda:reference.update(labels,old.clone()))
            row.update(full_update_same_labels_s=fulltime,center_max_error=float((expected-centers).abs().max()),
                       center_relative_l2=float(torch.norm(expected-centers)/torch.norm(expected)))
            # Actual linear-system residual against independently reconstructed
            # FP64 systems, including cache accumulation and solve error.
            residuals=[]
            for k in [0,17,257,1023,1999]:
                ids=torch.nonzero(labels==k).flatten()
                if not len(ids):continue
                data=x[ids].double(); weights=builder.b[ids].double()
                y=data*builder.a[ids,None].double()
                matrix=weights.sum()*reference.eye.double()+(eta[0].double()-1)*(y.T@y)+1e-8*reference.eye.double()
                rhs=eta[0].double()*(data*weights[:,None]).sum(0)
                residuals.append(float(torch.norm(matrix@centers[k].double()-rhs)/torch.norm(rhs)))
            row['max_sampled_fp64_relative_residual']=max(residuals,default=0.)
        result['iterations'].append(row)
        a.output.write_text(json.dumps(result,indent=2)+'\n')
        print(row,flush=True)
        if shift<1e-5:break
    result.update(status='complete',fallbacks=builder.fallbacks)
    a.output.write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__': main()
