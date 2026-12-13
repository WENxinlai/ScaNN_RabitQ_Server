"""Fixed-20-iteration training. Instrumentation is separate from formal timing."""
import builtins
import time
import types
from collections import defaultdict
import torch
from baseline.partition_opt import trainer as reference
from .api import extension,csr,update,Assigner


class Timeline:
    def __init__(self):self.events=defaultdict(list);self.host_wait=0.
    def run(self,name,fn):
        a,b=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
        a.record();out=fn();b.record();self.events[name].append((a,b));return out
    def start(self):
        e=torch.cuda.Event(enable_timing=True);e.record();return e
    def end(self,name,a):
        b=torch.cuda.Event(enable_timing=True);b.record();self.events[name].append((a,b))
    def scalar(self,t):
        start=time.perf_counter();v=builtins.float(t);self.host_wait+=time.perf_counter()-start;return v
    def finish(self):
        torch.cuda.synchronize()
        return {k:sum(a.elapsed_time(b) for a,b in pairs)/1000 for k,pairs in self.events.items()}


@torch.no_grad()
def fit(x,variant,frac,profile=False,batch=4096):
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
    builder=reference.SphericalBuilder(train,torch.ones(len(train),1,device=x.device),batch_size=batch,
                cluster_tile=2000,update_mode='spherical',solve_batch=64)
    mixed=True
    th=stage('fp16_prepare_s',lambda:train.half()) if mixed else None
    ch=stage('fp16_prepare_s',lambda:centers.half()) if mixed else None
    history=[];previous=None
    assign=Assigner(variant,batch,len(centers),x.device,timeline)
    def torch_update(labels,c):
        # CUDA bincount dynamically determines output length through host scalars.
        # Use an explicitly sized histogram to keep the entire iteration asynchronous.
        counts=op.counts(labels,len(c));sums=torch.zeros_like(c)
        sums.index_add_(0,labels,train);means=sums/counts.clamp_min(1)[:,None]
        norms=means.norm(dim=1);valid=(counts>0)&(norms>0)
        return torch.where(valid[:,None],means/norms.clamp_min(1e-20)[:,None],c)
    for iteration in range(20):
        labels,_=assign(th,ch);old=centers.clone()
        if variant!='b0_cublas_fp16_async':centers,ch=stage('update_and_norm_s',lambda:update(train,labels,centers))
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
    labels,values=assign(full_half,ch,final=True)
    order,offsets,counts=stage('final_csr_s',lambda:csr(labels,len(centers)))
    torch.cuda.synchronize();total=time.perf_counter()-start;final_s=time.perf_counter()-final_start
    peak=torch.cuda.max_memory_allocated();reserved=torch.cuda.max_memory_reserved()
    result=dict(centers=centers,labels=labels,order=order,offsets=offsets,losses=-values,
        metadata=dict(times=dict(total_partition_time=total,train_time=train_s,final_assign_and_layout_s=final_s),
        iterations=20,history=torch.stack(history).cpu().tolist(),n_train=ntrain,initial_ids=initial.cpu().tolist(),
        input_resident_bytes=resident,peak_active_bytes=peak,incremental_peak_bytes=peak-resident,reserved_peak_bytes=reserved,
        config=dict(k=2000,max_iters=20,seed=100,frac=frac,method=variant,batch_size=batch),fixed_size_histogram=True))
    if timeline:
        result['profile']=timeline.finish();result['profile']['host_sync_wait_s']=0.
        result['profile']['final_assign_and_layout_s']=final_s;result['profile']['assignment_includes_final']=False
        p=result['profile'];p['argmax_or_overlap_s']=p.get('assignment_span_s',0.) if variant.startswith('b3') else p.get('argmax_event_s',0.)+p.get('assignment_store_s',0.)
        p['argmax_or_overlap_definition']='b3: joint assignment span, overlapping GEMM included; b0-b2: argmax plus label/value copies'
        p['do_not_stack_gemm_with_overlap']=variant.startswith('b3')
    return result
