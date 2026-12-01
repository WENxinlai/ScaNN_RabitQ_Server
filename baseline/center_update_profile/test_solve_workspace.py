"""Correctness-only checks crossing batch boundaries and changing active counts."""
import hashlib
import json
from pathlib import Path
import torch
from baseline.center_update_profile.run import setup,new_builder
from baseline.center_update_profile.fused import FusedCenterBuilder
from baseline.center_update_profile.solve_workspace import SolveWorkspaceBuilder,load_ops

ROOT=Path('/home/lwx')
OUT=ROOT/'V100/index_build_optimization/20261201_center_solve_workspace/CORRECTNESS.json'


def main():
    setup();load_ops();torch.manual_seed(100);checks=[]
    for d in (128,200,512):
        x=torch.nn.functional.normalize(torch.randn(521,d,device='cuda'),dim=1)
        ref=new_builder(x,FusedCenterBuilder)
        # SPD systems plus noncontiguous active IDs; 513 crosses 64 and 256 boundaries.
        z=torch.randn(513,d,8,device='cuda')*.01
        gram=torch.bmm(z,z.transpose(1,2));vector=torch.randn(513,d,device='cuda')
        weight=torch.ones(513,device='cuda')*2
        initial=torch.randn(513,d,device='cuda')
        for batch in (64,256,2000):
            for reuse in (False,True):
                candidate=new_builder(x,SolveWorkspaceBuilder)
                candidate.linear_batch=batch;candidate.reuse_workspace=reuse
                candidate.workspace_ops=load_ops() if reuse else None
                ref.gram=gram.clone();ref.vector=vector.clone();ref.weight=weight.clone()
                candidate.gram=gram.clone();candidate.vector=vector.clone();candidate.weight=weight.clone()
                ca=initial.clone();cb=initial.clone()
                stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for n in (513,257,65,1,0,513):
                        active=torch.arange(512,512-n,-1,device='cuda')
                        ref._solve(active,ca);candidate._solve(active,cb)
                        assert torch.equal(ca,cb),(d,batch,reuse,n,'solve',float((ca-cb).abs().max()))
                    # Failures in multiple batches; status storage must not be overwritten.
                    bad=torch.tensor([0,70,256,512],device='cuda')
                    ref.gram[bad]=-torch.eye(d,device='cuda');ref.weight[bad]=0
                    candidate.gram[bad]=ref.gram[bad];candidate.weight[bad]=0
                    ref.fallbacks=0;candidate.fallbacks=0
                    active=torch.arange(513,device='cuda')
                    ref._solve(active,ca);candidate._solve(active,cb)
                    assert ref.fallbacks==candidate.fallbacks==4
                    assert torch.equal(ca,cb),(d,batch,reuse,'fallback')
                stream.synchronize()
                if reuse:
                    pointers={k:v.data_ptr() for k,v in candidate.workspace.items()}
                    candidate._solve(torch.arange(65,device='cuda'),cb)
                    assert pointers=={k:v.data_ptr() for k,v in candidate.workspace.items()}
                del candidate
                # Full trajectory on 73 centers crosses the original 64 batch boundary.
                ref2=new_builder(x,FusedCenterBuilder);cand2=new_builder(x,SolveWorkspaceBuilder)
                cand2.linear_batch=batch;cand2.reuse_workspace=reuse;cand2.workspace_ops=load_ops() if reuse else None
                ca=x[:73].clone();cb=ca.clone()
                for step in range(4):
                    la,va=ref2.assign(ca);lb,vb=cand2.assign(cb)
                    assert torch.equal(la,lb) and torch.equal(va,vb)
                    ref2.update(la,ca);cand2.update(lb,cb)
                    assert torch.equal(ca,cb),(d,batch,reuse,step,'trajectory')
                    assert cand2.solve_batch==64
                    for name in ('gram','vector','weight'):
                        assert torch.equal(getattr(ref2,name),getattr(cand2,name)),name
                checks.append(dict(d=d,batch=batch,reuse=reuse,exact=True,trajectory_steps=4,
                    active_counts=[513,257,65,1,0,513],fallbacks=4,nondefault_stream=True))
                print(checks[-1],flush=True)
                del ref2,cand2
    paths=[Path(__file__),Path(__file__).with_name('solve_workspace.py'),Path(__file__).with_name('solve_workspace.cu')]
    OUT.parent.mkdir(parents=True,exist_ok=True)
    OUT.write_text(json.dumps(dict(status='complete',checks=checks,sha256={str(p.relative_to(ROOT)):
        hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}),indent=2)+'\n')


if __name__=='__main__':main()
