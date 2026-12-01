"""Decouple solve batch size from statistics buckets; optional reusable outputs."""
from pathlib import Path
import torch
from baseline.center_update_profile.fused import FusedCenterBuilder

_ops=None


def load_ops():
    global _ops
    if _ops is None:
        from torch.utils.cpp_extension import load
        _ops=load(name='center_solve_workspace_v1',sources=[str(Path(__file__).with_suffix('.cu'))],
                  extra_cuda_cflags=['-O3','--fmad=false'],extra_cflags=['-O3'])
    return _ops


class SolveWorkspaceBuilder(FusedCenterBuilder):
    def __init__(self,*args,linear_batch=64,reuse_workspace=False,**kwargs):
        super().__init__(*args,**kwargs)
        if linear_batch<self.solve_batch:raise ValueError('linear_batch must be >= statistics batch')
        if not self.fuse_system:raise ValueError('Requires fused system preparation')
        self.linear_batch=linear_batch;self.reuse_workspace=reuse_workspace
        self.workspace_ops=load_ops() if reuse_workspace else None
        self.workspace=None

    def _ranges(self,n):
        # Keep the reference's <64 tail size. Batch=1 may select a different
        # solver path and change rounding if merged into a larger batch.
        bulk=n//self.solve_batch*self.solve_batch
        width=max(self.solve_batch,self.linear_batch//self.solve_batch*self.solve_batch)
        for start in range(0,bulk,width):
            yield start,min(start+width,bulk)
        if bulk<n:yield bulk,n

    def _allocate_workspace(self,k):
        d=self.x.shape[1];b=min(k,self.linear_batch)
        if self.workspace is None:
            options=dict(device=self.x.device,dtype=self.x.dtype)
            self.workspace=dict(
                matrix=torch.empty((b,d,d),**options),rhs=torch.empty((b,d,1),**options),
                factor=torch.empty((b,d,d),**options).transpose(-1,-2),
                answer=torch.empty((b,d,1),**options),
                # Preserve every batch's status until the single final host transfer.
                status=torch.empty(k,device=self.x.device,dtype=torch.int32))
        else:
            assert self.workspace['status'].numel()==k,'Builder cannot change cluster count'

    def _solve(self,active,centers):
        if not self.reuse_workspace:
            infos=[]
            for start,end in self._ranges(len(active)):
                ks=active[start:end]
                matrix,rhs=self.center_ops.prepare(ks,self.gram,self.vector,self.weight,self.eta)
                factor,info=torch.linalg.cholesky_ex(matrix,check_errors=False)
                answer=torch.cholesky_solve(rhs,factor)
                self.center_ops.scatter(ks,answer,self.eta,centers);infos.append(info)
            statuses=torch.cat(infos).cpu().tolist() if infos else []
            self._fallback(active,centers,statuses)
            return
        if not len(active):return
        self._allocate_workspace(len(centers));w=self.workspace
        for start,end in self._ranges(len(active)):
            ks=active[start:end];n=len(ks)
            matrix=w['matrix'][:n];rhs=w['rhs'][:n];factor=w['factor'][:n];answer=w['answer'][:n]
            info=w['status'][start:start+n]
            self.workspace_ops.prepare_into(ks,self.gram,self.vector,self.weight,self.eta,matrix,rhs)
            torch.linalg.cholesky_ex(matrix,check_errors=False,out=(factor,info))
            torch.cholesky_solve(rhs,factor,out=answer)
            self.center_ops.scatter(ks,answer,self.eta,centers)
        statuses=w['status'][:len(active)].cpu().tolist()
        self._fallback(active,centers,statuses)

    def _fallback(self,active,centers,statuses):
        for j,status in enumerate(statuses):
            if status:
                key=active[j:j+1]
                matrix=self.weight[key,None,None]*self.eye+(self.eta[0]-1)*self.gram[key]
                matrix+=1e-8*self.eye
                centers[key]=self.eta[0]*torch.linalg.solve(matrix,self.vector[key])
                self.fallbacks+=1
