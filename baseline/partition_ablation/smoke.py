"""Small correctness checks only; does not report performance."""
import argparse
import json
from pathlib import Path
import numpy as np


def main():
    p=argparse.ArgumentParser();p.add_argument('--engine', choices=['torch','cuvs','faiss'], required=True)
    p.add_argument('--output', type=Path, required=True);a=p.parse_args()
    rng=np.random.default_rng(100)
    x=rng.normal(size=(521,128)).astype('f4');x/=np.linalg.norm(x,axis=1,keepdims=True)
    initial=x[:8].copy();records=[]
    if a.engine=='torch':
        import torch
        from .controlled import make_builder, fit
        torch.set_num_threads(8);torch.set_grad_enabled(False)
        torch.backends.cuda.matmul.allow_tf32=False
        gx=torch.from_numpy(x).cuda();gc=torch.from_numpy(initial).cuda()
        for method in ('ordinary','spherical','anisotropic'):
            builder=make_builder(gx,method,8)
            labels,losses=builder.assign(gc)
            xd,cd=x.astype('f8'),initial.astype('f8')
            residual=xd[:,None,:]-cd[None,:,:]
            normsq=(xd*xd).sum(1)
            parallel=(residual*xd[:,None,:]).sum(2)**2/normsq[:,None]
            eta=builder.eta.cpu().numpy().ravel().astype('f8')
            expected=(residual**2).sum(2)+(eta[:,None]-1)*parallel
            assert np.array_equal(labels.cpu().numpy(),expected.argmin(1))
            assert np.max(np.abs(losses.cpu().numpy()-expected.min(1)))<2e-6
            new=builder.update(labels,gc.clone()).cpu().numpy()
            oracle=initial.astype('f8').copy();lab=labels.cpu().numpy()
            for j in range(8):
                points=xd[lab==j]
                if len(points)==0:continue
                if method=='anisotropic':
                    # Independent FP64 construction of the existing weighted system.
                    e=eta[0];norm=np.linalg.norm(points,axis=1)
                    wa=norm**(.5*(e-3));wb=norm**(e-1)
                    y=points*wa[:,None]
                    mat=np.eye(128)*(wb.sum()+1e-8)+(e-1)*(y.T@y)
                    oracle[j]=np.linalg.solve(mat,e*(points*wb[:,None]).sum(0))
                else:
                    oracle[j]=points.mean(0)
                    if method=='spherical':oracle[j]/=np.linalg.norm(oracle[j])
            error=float(np.max(np.abs(new-oracle)));assert error<2e-6,error
            c,l,order,counts,info=fit(gx,gc,method,max_iters=3)
            assert len(order.unique())==len(x) and int(counts.sum())==len(x)
            check=make_builder(gx,method,8).assign(c)[0]
            assert torch.equal(l,check)
            # Duplicate initial centers force an empty cluster; it must be retained.
            duplicate=gc.clone();duplicate[7]=duplicate[0]
            bb=make_builder(gx,method,8);ll,_=bb.assign(duplicate)
            empty=torch.bincount(ll,minlength=8)==0
            updated=bb.update(ll,duplicate.clone())
            assert empty.any() and torch.equal(updated[empty],duplicate[empty])
            records.append(dict(method=method,update_fp64_max_error=error,
                assignment_fp64_equal=True,final_assignment_verified=True,empty_center_retained=True))
    elif a.engine=='cuvs':
        import cupy as cp
        from .native import cuvs_balanced
        c,l,order,counts,info=cuvs_balanced(cp.asarray(x),8,3)
        cp.cuda.runtime.deviceSynchronize();cn,ln=cp.asnumpy(c),cp.asnumpy(l)
        distance=((x.astype('f8')[:,None,:]-cn.astype('f8')[None,:,:])**2).sum(2)
        regret=distance[np.arange(len(x)),ln]-distance.min(1)
        assert regret.max()<2e-6 and int(counts.sum())==len(x)
        assert len(np.unique(cp.asnumpy(order)))==len(x) and np.isfinite(cn).all()
        records.append(dict(**info,nearest_center_max_regret=float(regret.max())))
    else:
        from .native import faiss_cpu
        for spherical in (False,True):
            c,l,info=faiss_cpu(x,initial,spherical,iterations=1)
            d=((x.astype('f8')[:,None,:]-initial.astype('f8')[None,:,:])**2).sum(2)
            labels=d.argmin(1);expected=np.stack([x[labels==j].astype('f8').mean(0) for j in range(8)])
            if spherical:expected/=np.linalg.norm(expected,axis=1,keepdims=True)
            error=float(np.abs(c-expected).max());assert error<2e-6
            records.append(dict(**info,explicit_init_one_step_max_error=error))
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(dict(status='passed',scope='small correctness only',records=records),indent=2)+'\n')
    print(a.output,flush=True)


if __name__=='__main__':main()
