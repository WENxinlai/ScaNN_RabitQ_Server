"""FP32 SIMT assignment candidates. No production default changes."""
from pathlib import Path
import torch
from baseline.assignment_layout_v2.fused import LayoutBuilder,load_ops as load_store
_ops=None

def load_ops():
    global _ops
    if _ops is None:
        from torch.utils.cpp_extension import load
        _ops=load(name='assignment_gemm_loss_v1',sources=[str(Path(__file__).with_name('ops.cu'))],
            extra_cflags=['-O3'],extra_cuda_cflags=['-O3','--fmad=false'])
    return _ops

class GemmBuilder(LayoutBuilder):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs);self.gemm_ops=load_ops();self.gemm_variant='fused'

    def assign(self,centers):
        n,k=len(self.x),len(centers)
        if self.cluster_tile<k:raise ValueError('Requires full-center tile')
        if self.cached_centers is None:
            self.loss_cache=torch.empty((n,k),device=self.x.device)
            changed=torch.arange(k,device=self.x.device)
        else:changed=torch.nonzero((centers!=self.cached_centers).any(dim=1)).flatten()
        if len(changed):
            selected=centers[changed];cn=torch.norm(selected,p=2,dim=1).square()
            for i in range(0,n,self.batch_size):
                stop=min(i+self.batch_size,n)
                args=(self.x[i:stop],selected,self.normsq[i:stop],cn,self.eta[i:stop],changed)
                if self.gemm_variant=='fused':
                    self.gemm_ops.run(*args,self.loss_cache[i:stop],True)
                else:
                    dots=torch.empty((stop-i,len(changed)),device=self.x.device)
                    self.gemm_ops.run(*args,dots,False)
                    self.assignment_ops.store(dots,self.normsq[i:stop],cn,self.eta[i:stop],changed,self.loss_cache[i:stop])
        self.cached_centers=centers.clone();self.recomputed_centers=len(changed)
        losses,labels=self.loss_cache.min(1)
        invalid=torch.isnan(losses)|(losses==float('inf'))
        labels.masked_fill_(invalid,-1);losses.masked_fill_(invalid,float('inf'))
        return labels,losses
