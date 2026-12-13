"""Fixed-20-iteration training. Instrumentation is separate from formal timing."""
import builtins
import time
import types
from collections import defaultdict
import torch
from baseline.partition_opt import trainer as reference
from .api import extension,csr,update


class Timeline:
    def __init__(self):self.events=defaultdict(list);self.host_wait=0.
    def run(self,name,fn):
        a,b=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
        a.record();out=fn();b.record();self.events[name].append((a,b));return out
    def scalar(self,t):
        start=time.perf_counter();v=builtins.float(t);self.host_wait+=time.perf_counter()-start;return v
    def finish(self):
        torch.cuda.synchronize()
        return {k:sum(a.elapsed_time(b) for a,b in pairs)/1000 for k,pairs in self.events.items()}


def reference_fit(x,frac,profile=False):
    cfg=reference.Config(method='spherical',frac=frac,k=2000,max_iters=20,reference_tol=0.)
    if not profile:return reference.fit(x,cfg)
    timeline=Timeline();instances=[0]
    class Instrumented(reference.SphericalBuilder):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs);self.final_pass=instances[0]>0;instances[0]+=1
        def assign(self,centers):
            labels=torch.empty(len(self.x),device=x.device,dtype=torch.long)
            values=torch.empty(len(self.x),device=x.device)
            for lo in range(0,len(self.x),self.batch_size):
                score=timeline.run('final_gemm_s' if self.final_pass else 'assign_gemm_s',lambda:self.x[lo:lo+self.batch_size]@centers.T)
                v,i=timeline.run('final_argmax_s' if self.final_pass else 'assign_argmax_s',lambda:score.max(1))
                def store():labels[lo:lo+self.batch_size]=i;values[lo:lo+self.batch_size]=-v
                timeline.run('final_store_s' if self.final_pass else 'assignment_store_s',store)
            return labels,values
        def update(self,labels,centers):
            return timeline.run('update_and_norm_s',lambda:super(Instrumented,self).update(labels,centers))
    context=dict(reference.fit.__wrapped__.__globals__) if hasattr(reference.fit,'__wrapped__') else dict(reference.fit.__globals__)
    original=reference.fit.__wrapped__ if hasattr(reference.fit,'__wrapped__') else reference.fit
    context.update(SphericalBuilder=Instrumented,float=timeline.scalar)
    cloned=types.FunctionType(original.__code__,context,original.__name__,original.__defaults__,original.__closure__)
    with torch.no_grad():result=cloned(x,cfg)
    times=timeline.finish();times['host_sync_wait_s']=timeline.host_wait
    # Final pass and CSR are kept separate from the 20 training iterations.
    times['final_assign_and_layout_s']=result['metadata']['times']['final_assign_time']+result['metadata']['times']['organize_time']
    times['assignment_includes_final']=False
    result['profile']=times
    return result


@torch.no_grad()
def fit(x,variant,frac,profile=False):
    if variant=='pytorch_fp32':return reference_fit(x,frac,profile)
    op=extension();timeline=Timeline() if profile else None
    def stage(name,fn):return timeline.run(name,fn) if timeline else fn()
    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
    resident=torch.cuda.memory_allocated();start=time.perf_counter()
    g=torch.Generator(device='cpu').manual_seed(100);permutation=torch.randperm(len(x),generator=g)
    ntrain=int(len(x)*frac);train_ids=permutation[:ntrain].to(x.device)
    train=x if frac==1 else x[train_ids]
    eligible=permutation[(x.norm(dim=1)>0).cpu()[permutation]]
    initial=eligible[:2000].to(x.device);centers=x[initial].clone()
    # Retain the reference builder's setup in every variant, so removal of its
    # unused AVQ buffers does not masquerade as assignment/update acceleration.
    builder=reference.SphericalBuilder(train,torch.ones(len(train),1,device=x.device),batch_size=4096,
                cluster_tile=2000,update_mode='spherical',solve_batch=64)
    mixed=variant!='fp32_async'
    th=stage('fp16_prepare_s',lambda:train.half()) if mixed else None
    ch=stage('fp16_prepare_s',lambda:centers.half()) if mixed else None
    history=[];previous=None
    def assign(data,half_data,c,hc,final=False):
        if variant in ['v2_wmma_fused_argmax','v3_full_cuda']:
            return stage('final_fused_assign_s' if final else 'fused_assign_s',lambda:op.assign(half_data,hc))
        labels=torch.empty(len(data),device=x.device,dtype=torch.long);values=torch.empty(len(data),device=x.device)
        for lo in range(0,len(data),4096):
            score=stage('final_gemm_s' if final else 'assign_gemm_s',lambda:op.gemm(half_data[lo:lo+4096],hc) if mixed else data[lo:lo+4096]@c.T)
            v,i=stage('final_argmax_s' if final else 'assign_argmax_s',lambda:score.max(1))
            def store():labels[lo:lo+4096]=i;values[lo:lo+4096]=v
            stage('final_store_s' if final else 'assignment_store_s',store)
        return labels,values
    def torch_update(labels,c):
        # CUDA bincount dynamically determines output length through host scalars.
        # Use an explicitly sized histogram to keep the entire iteration asynchronous.
        counts=op.counts(labels,len(c));sums=torch.zeros_like(c)
        sums.index_add_(0,labels,train);means=sums/counts.clamp_min(1)[:,None]
        norms=means.norm(dim=1);valid=(counts>0)&(norms>0)
        return torch.where(valid[:,None],means/norms.clamp_min(1e-20)[:,None],c)
    for iteration in range(20):
        labels,_=assign(train,th,centers,ch);old=centers.clone()
        if variant=='v3_full_cuda':centers,ch=stage('update_and_norm_s',lambda:update(train,labels,centers))
        else:
            centers=stage('update_and_norm_s',lambda:torch_update(labels,centers))
            if mixed:ch=stage('center_fp16_s',lambda:centers.half())
        def bookkeep():
            shift=(centers-old).norm();relative=shift/old.norm().clamp_min(1e-20)
            changed=shift.new_tensor(0.) if previous is None else (labels!=previous).float().mean()
            return torch.stack((shift,relative,changed))
        history.append(stage('iteration_bookkeeping_gpu_s',bookkeep));previous=labels
    # No per-iteration Tensor.item(), bool(Tensor), CPU copy or synchronize().
    torch.cuda.synchronize();train_s=time.perf_counter()-start
    final_start=time.perf_counter()
    full_half=th if mixed and frac==1 else (stage('final_fp16_s',lambda:x.half()) if mixed else None)
    labels,values=assign(x,full_half,centers,ch,final=True)
    order,offsets,counts=stage('final_csr_s',lambda:csr(labels,len(centers)))
    torch.cuda.synchronize();total=time.perf_counter()-start;final_s=time.perf_counter()-final_start
    peak=torch.cuda.max_memory_allocated();reserved=torch.cuda.max_memory_reserved()
    result=dict(centers=centers,labels=labels,order=order,offsets=offsets,losses=-values,
        metadata=dict(times=dict(total_partition_time=total,train_time=train_s,final_assign_and_layout_s=final_s),
        iterations=20,history=torch.stack(history).cpu().tolist(),n_train=ntrain,initial_ids=initial.cpu().tolist(),
        input_resident_bytes=resident,peak_active_bytes=peak,incremental_peak_bytes=peak-resident,reserved_peak_bytes=reserved,
        config=dict(k=2000,max_iters=20,seed=100,frac=frac,method=variant),fixed_size_histogram=True))
    if timeline:
        result['profile']=timeline.finish();result['profile']['host_sync_wait_s']=0.
        result['profile']['final_assign_and_layout_s']=final_s;result['profile']['assignment_includes_final']=False
    return result
