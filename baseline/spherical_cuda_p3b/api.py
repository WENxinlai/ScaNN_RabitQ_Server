from functools import lru_cache
from pathlib import Path
import torch
from torch.utils.cpp_extension import load

@lru_cache(None)
def extension():
    return load(name='spherical_p3b_sm70_v1',sources=[str(Path(__file__).with_name('ops.cu'))],
        extra_cflags=['-O3'],extra_cuda_cflags=['-O3','--fmad=false','-lineinfo'],extra_ldflags=['-lcublas'],verbose=True)

@torch.no_grad()
def csr(labels,k):
    counts=extension().counts(labels,k);order=labels.argsort()
    offsets=torch.cat((counts.new_zeros(1),counts.cumsum(0)))
    return order,offsets,counts

@torch.no_grad()
def update(x,labels,centers):
    order,offsets,_=csr(labels,len(centers))
    return extension().update(x,order,offsets,centers,8)

class Assigner:
    """Persistent scores and dependency events, allocated inside fresh build."""
    def __init__(self,variant,batch,k,device,timeline=None):
        self.variant,self.batch,self.k,self.timeline=variant,batch,k,timeline
        self.op=extension();self.dual=variant.startswith('b3');self.vec=variant.startswith(('b2','b3'))
        self.buffers=[torch.empty(batch,k,device=device) for _ in range(2 if self.dual else 1)] if self.vec else []
        if self.dual:
            self.gemm_stream=torch.cuda.Stream(device=device);self.reduce_stream=torch.cuda.Stream(device=device)
            self.ready=[torch.cuda.Event(enable_timing=False) for _ in range(2)]
            self.consumed=[torch.cuda.Event(enable_timing=False) for _ in range(2)]
            self.begin=torch.cuda.Event(enable_timing=False)
            for e in self.consumed:e.record()

    def stage(self,name,fn):return self.timeline.run(name,fn) if self.timeline else fn()

    def __call__(self,x,c,final=False):
        labels=torch.empty(len(x),device=x.device,dtype=torch.long);values=torch.empty(len(x),device=x.device)
        prefix='final_' if final else ''
        span=self.timeline.start() if self.timeline else None
        if self.dual:
            parent=torch.cuda.current_stream(x.device)
            self.begin.record(parent);self.gemm_stream.wait_event(self.begin)
        for batch,lo in enumerate(range(0,len(x),self.batch)):
            n=min(self.batch,len(x)-lo);xb=x[lo:lo+n]
            if self.dual:
                slot=batch&1;buf=self.buffers[slot][:n]
                with torch.cuda.stream(self.gemm_stream):
                    self.gemm_stream.wait_event(self.consumed[slot])
                    self.stage(prefix+'assign_gemm_s',lambda:self.op.gemm_out(xb,c,buf))
                    self.ready[slot].record()
                with torch.cuda.stream(self.reduce_stream):
                    self.reduce_stream.wait_event(self.ready[slot])
                    self.stage(prefix+'argmax_event_s',lambda:self.op.argmax_out(buf,labels,values,lo))
                    self.consumed[slot].record()
            elif self.vec:
                buf=self.buffers[0][:n]
                self.stage(prefix+'assign_gemm_s',lambda:self.op.gemm_out(xb,c,buf))
                self.stage(prefix+'argmax_event_s',lambda:self.op.argmax_out(buf,labels,values,lo))
            else:
                scores=self.stage(prefix+'assign_gemm_s',lambda:self.op.gemm(xb,c))
                v,i=self.stage(prefix+'argmax_event_s',lambda:scores.max(1))
                def store():labels[lo:lo+n]=i;values[lo:lo+n]=v
                self.stage(prefix+'assignment_store_s',store)
        if self.dual:
            # The default stream owns tensor allocation/lifetime and all updates.
            # Both producers join before consumers/free/reuse on that stream.
            parent.wait_stream(self.gemm_stream);parent.wait_stream(self.reduce_stream)
        if self.timeline:self.timeline.end(prefix+'assignment_span_s',span)
        return labels,values
