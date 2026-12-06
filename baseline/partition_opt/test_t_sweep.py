"""Correctness gates for W1's low/high eta regimes; no performance claims."""
import argparse
from dataclasses import replace
import torch
from .bench_solvers import dump
from .solvers import legacy_weights, MatrixFreeSystem
from .trainer import fit
from .t_sweep import TS, OUT, grid, assignment_audit


@torch.no_grad()
def run(device):
    torch.set_num_threads(1);torch.manual_seed(100)
    torch.backends.cuda.matmul.allow_tf32=False
    cases=[]
    for d in (16,128):
        x=torch.nn.functional.normalize(torch.randn(89,d,device=device,dtype=torch.float64),dim=1)
        x[10]=0
        labels=torch.arange(len(x),device=device)%7
        old=torch.randn(8,d,device=device,dtype=x.dtype)*.01
        for t in TS:
            w=legacy_weights(x,t);system=MatrixFreeSystem(x,labels,8,w,chunk_rows=19)
            matrices=torch.stack([system.alpha[j]*torch.eye(d,device=device,dtype=x.dtype)+
                x[labels==j].T@(x[labels==j]*w.quadratic[labels==j,None]) for j in range(8)])
            exact=torch.linalg.solve(matrices,system.rhs);exact[-1]=old[-1]
            error=float((system.cg(old,100)-exact).norm()/exact.norm())
            assert error<1e-9,(d,t,error)
            assert torch.equal(system.cg(old,3)[-1],old[-1])
            vals=[]
            for r in (0,1,2,3):
                c=old if r==0 else system.cg(old,r)
                vals.append(float((c*system.apply(c)).sum()-2*(c*system.rhs).sum()))
            assert all(b<=a+1e-9 for a,b in zip(vals,vals[1:]))
            cases.append(dict(d=d,T=t,relative_error=error,cg3_objectives=vals))
    training=[]
    if device=='cuda':
        x=torch.nn.functional.normalize(torch.randn(257,128,device=device),dim=1).contiguous();x[10]=0
        for ds,name,cfg in grid()[:16]:
            cfg=replace(cfg,k=8)
            z=fit(x,cfg)
            assert len(z['metadata']['history'])==(20 if cfg.method=='spherical' else 18)
            audit=assignment_audit(x,z['centers'],z['labels'],cfg)
            assert torch.isfinite(z['centers']).all()
            training.append(dict(name=name,audit=audit,rounds=len(z['metadata']['history'])))
    result=dict(passed=True,device=device,solver_cases=cases,training_cases=training,
                grid_size=len(grid()),tests='signed quadratic weights; zero vector; empty cluster; fixed rounds; FP64 assignment')
    assert len(grid())==48
    dump(OUT/f'CORRECTNESS_{device}.json',result)
    print('PASS',device,len(cases),len(training))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--device',default='cpu',choices=['cpu','cuda']);run(p.parse_args().device)
