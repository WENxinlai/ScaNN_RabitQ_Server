"""Opt-in center-update fusions; unchanged bmm, Cholesky, solve and refresh rules."""
from pathlib import Path
import torch
from baseline.index_build_kernels.cached import CachedBuilder

_ops=None
def load_ops():
    global _ops
    if _ops is None:
        from torch.utils.cpp_extension import load
        _ops=load(name='center_update_fusions_v1',sources=[str(Path(__file__).with_suffix('.cu'))],
                  extra_cuda_cflags=['-O3','--fmad=false'],extra_cflags=['-O3'])
    return _ops


class FusedCenterBuilder(CachedBuilder):
    def __init__(self,*args,fuse_stats=True,fuse_system=True,**kwargs):
        super().__init__(*args,**kwargs)
        self.center_ops=load_ops();self.fuse_stats=fuse_stats;self.fuse_system=fuse_system

    def _statistics(self,rows,keys,signs,k,replace):
        if not self.fuse_stats:return super()._statistics(rows,keys,signs,k,replace)
        order=torch.argsort(keys);rows=rows[order];signs=signs[order]
        counts=torch.bincount(keys,minlength=k)
        offsets=torch.cat((counts.new_zeros(1),counts.cumsum(0)))
        sizes=counts.cpu().tolist();buckets={}
        for key,size in enumerate(sizes):
            if size:buckets.setdefault(1 << (size-1).bit_length(),[]).append(key)
        for padded,members in sorted(buckets.items()):
            width=max(1,min(self.solve_batch,(32*1024**2)//(padded*self.x.shape[1])))
            for start in range(0,len(members),width):
                ks=torch.tensor(members[start:start+width],device=self.x.device)
                col=torch.arange(padded,device=self.x.device)[None,:]
                valid=col<counts[ks,None]
                pos=(offsets[ks,None]+col).clamp(max=len(rows)-1)
                ids=rows[pos];x=self.x[ids]
                a=torch.where(valid,self.a[ids],0.);b=torch.where(valid,self.b[ids],0.)
                sign=signs[pos];y=x*a[:,:,None]
                right=y if replace else y*sign[:,:,None]
                gram=torch.bmm(y.transpose(1,2),right)
                weighted=b if replace else b*sign
                vector=(x*weighted[:,:,None]).sum(dim=1);weight=weighted.sum(dim=1)
                self.center_ops.write_stats(ks,gram,vector,weight,self.gram,self.vector,self.weight,replace)

    def _solve(self,active,centers):
        if not self.fuse_system:return super()._solve(active,centers)
        infos=[]
        for start in range(0,len(active),self.solve_batch):
            ks=active[start:start+self.solve_batch]
            matrix,rhs=self.center_ops.prepare(ks,self.gram,self.vector,self.weight,self.eta)
            factor,info=torch.linalg.cholesky_ex(matrix,check_errors=False)
            answer=torch.cholesky_solve(rhs,factor)
            self.center_ops.scatter(ks,answer,self.eta,centers);infos.append(info)
        if infos:
            statuses=torch.cat(infos).cpu().tolist()
            for j,status in enumerate(statuses):
                if status:
                    key=active[j:j+1]
                    matrix=self.weight[key,None,None]*self.eye+(self.eta[0]-1)*self.gram[key]
                    matrix+=1e-8*self.eye
                    centers[key]=self.eta[0]*torch.linalg.solve(matrix,self.vector[key])
                    self.fallbacks+=1
