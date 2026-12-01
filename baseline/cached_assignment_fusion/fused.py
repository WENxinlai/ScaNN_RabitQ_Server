"""Opt-in cached assignment fusion. GEMM shape and center-update path unchanged."""
from pathlib import Path
import torch
from baseline.center_update_profile.solve_workspace import SolveWorkspaceBuilder
_ops=None

def load_ops():
    global _ops
    if _ops is None:
        from torch.utils.cpp_extension import load
        _ops=load(name='cached_assignment_update_min_v1',sources=[str(Path(__file__).with_name('ops.cu'))],
            extra_cflags=['-O3'],extra_cuda_cflags=['-O3','--fmad=false'])
    return _ops

class FusedAssignmentBuilder(SolveWorkspaceBuilder):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs);self.assignment_ops=load_ops()

    def assign(self,centers):
        n,k=len(self.x),len(centers)
        if self.cluster_tile<k:raise ValueError('Requires full-center tile')
        if self.cached_centers is None:
            self.loss_cache=torch.empty((n,k),device=self.x.device)
            changed=torch.arange(k,device=self.x.device)
        else:changed=torch.nonzero((centers!=self.cached_centers).any(dim=1)).flatten()
        inverse=torch.full((k,),-1,device=self.x.device,dtype=torch.int64)
        inverse[changed]=torch.arange(len(changed),device=self.x.device)
        selected=centers[changed];cn=torch.norm(selected,p=2,dim=1).square()
        labels=torch.empty(n,device=self.x.device,dtype=torch.int64)
        losses=torch.empty(n,device=self.x.device)
        for i in range(0,n,self.batch_size):
            stop=min(i+self.batch_size,n)
            dots=torch.mm(self.x[i:stop],selected.T) if len(changed) else self.x.new_empty((stop-i,0))
            self.assignment_ops.run(dots,self.normsq[i:stop],cn,self.eta[i:stop],inverse,
                self.loss_cache[i:stop],labels[i:stop],losses[i:stop])
        self.cached_centers=centers.clone();self.recomputed_centers=len(changed)
        return labels,losses
