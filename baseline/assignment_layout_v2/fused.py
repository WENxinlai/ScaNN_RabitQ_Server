"""Isolated assignment layout ablation; production defaults are unchanged."""
from pathlib import Path
import torch
from baseline.center_update_profile.solve_workspace import SolveWorkspaceBuilder
_ops=None

def load_ops():
    global _ops
    if _ops is None:
        from torch.utils.cpp_extension import load
        _ops=load(name='assignment_layout_v2',sources=[str(Path(__file__).with_name('ops.cu'))],
            extra_cflags=['-O3'],extra_cuda_cflags=['-O3','--fmad=false'])
    return _ops

class LayoutBuilder(SolveWorkspaceBuilder):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.assignment_ops=load_ops();self.assignment_variant='warp'

    def assign(self,centers):
        n,k=len(self.x),len(centers)
        if self.cluster_tile<k:raise ValueError('Requires full-center tile')
        if self.cached_centers is None:
            self.loss_cache=torch.empty((n,k),device=self.x.device)
            changed=torch.arange(k,device=self.x.device)
        else:changed=torch.nonzero((centers!=self.cached_centers).any(dim=1)).flatten()
        fused=self.assignment_variant=='warp' or (self.assignment_variant=='hybrid' and len(changed)==k)
        if fused:
            inverse=torch.full((k,),-1,device=self.x.device,dtype=torch.int64)
            inverse[changed]=torch.arange(len(changed),device=self.x.device)
            labels=torch.empty(n,device=self.x.device,dtype=torch.int64)
            losses=torch.empty(n,device=self.x.device)
        if len(changed) or fused:
            selected=centers[changed];cn=torch.norm(selected,p=2,dim=1).square()
            for i in range(0,n,self.batch_size):
                stop=min(i+self.batch_size,n)
                dots=torch.mm(self.x[i:stop],selected.T) if len(changed) else self.x.new_empty((stop-i,0))
                args=(dots,self.normsq[i:stop],cn,self.eta[i:stop])
                if fused:self.assignment_ops.run(*args,inverse,self.loss_cache[i:stop],labels[i:stop],losses[i:stop])
                else:self.assignment_ops.store(*args,changed,self.loss_cache[i:stop])
        self.cached_centers=centers.clone();self.recomputed_centers=len(changed)
        if not fused:
            losses,labels=self.loss_cache.min(dim=1)
            invalid=torch.isnan(losses)|(losses==float('inf'))
            labels.masked_fill_(invalid,-1);losses.masked_fill_(invalid,float('inf'))
        return labels,losses
