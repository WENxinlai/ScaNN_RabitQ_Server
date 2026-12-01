"""Correctness only: never interpret these runs as performance measurements."""
import json
from pathlib import Path
import torch
from baseline.center_update_profile.fused import FusedCenterBuilder,load_ops
from baseline.center_update_profile.run import new_builder,setup
from baseline.index_build_kernels.cached import CachedBuilder
from baseline.partition_ablation.common import dump


def main():
    setup();ops=load_ops();results=[]
    for d in (128,200,512):
        torch.manual_seed(100)
        x=torch.nn.functional.normalize(torch.randn(257,d,device='cuda'),dim=1)
        for stats,system in ((True,False),(False,True),(True,True)):
            ref=new_builder(x,CachedBuilder);candidate=new_builder(x,FusedCenterBuilder)
            candidate.fuse_stats=stats;candidate.fuse_system=system
            ca=x[:8].clone();cb=ca.clone();labels=torch.arange(len(x),device='cuda')%7
            with torch.cuda.stream(torch.cuda.Stream()):
                # Input values were produced on the default stream.
                torch.cuda.current_stream().wait_stream(torch.cuda.default_stream())
                for step in range(23):
                    if step in (1,4,21):
                        labels=labels.clone();labels[:3]=(labels[:3]+1)%8
                    if step==3:labels=torch.arange(len(x),device='cuda')%7
                    ref.update(labels,ca);candidate.update(labels,cb)
                    for name in ('gram','vector','weight','previous_labels'):
                        assert torch.equal(getattr(ref,name),getattr(candidate,name)),(d,stats,system,step,name)
                    assert torch.equal(ca,cb),(d,stats,system,step,'center')
                # Explicit system matrices and RHS are bitwise-equal.
                ks=torch.tensor([0,2,5],device=x.device)
                matrix,rhs=ops.prepare(ks,ref.gram,ref.vector,ref.weight,ref.eta)
                expected=ref.weight[ks,None,None]*ref.eye+(ref.eta[0]-1)*ref.gram[ks]
                expected+=1e-8*ref.eye
                assert torch.equal(matrix,expected) and torch.equal(rhs[:,:,0],ref.vector[ks])
                # An indefinite but invertible system exercises the existing solve fallback.
                for builder in (ref,candidate):
                    builder.gram[0]=-torch.eye(d,device=x.device)
                    builder.weight[0]=0.
                active=torch.tensor([0],device=x.device)
                ref._solve(active,ca);candidate._solve(active,cb)
                assert ref.fallbacks==candidate.fallbacks==1
                assert torch.equal(ca,cb)
            torch.cuda.synchronize()
            # Complete cached assignment/update trajectory.
            ref=new_builder(x,CachedBuilder);candidate=new_builder(x,FusedCenterBuilder)
            candidate.fuse_stats=stats;candidate.fuse_system=system
            ca=x[:8].clone();cb=ca.clone()
            for step in range(4):
                la,va=ref.assign(ca);lb,vb=candidate.assign(cb)
                assert torch.equal(la,lb) and torch.equal(va,vb)
                ref.update(la,ca);candidate.update(lb,cb);assert torch.equal(ca,cb)
            results.append(dict(d=d,fuse_stats=stats,fuse_system=system,bitwise_equal=True,
                                fixed_label_steps=23,trajectory_steps=4,nondefault_stream=True,fallback=True))
    dump(Path('/home/lwx/V100/index_build_optimization/20261201_center_update_profile/FUSED_CORRECTNESS.json'),
         dict(status='complete',performance_tested=False,checks=results))
    print(json.dumps(results,indent=2))


if __name__=='__main__':main()
