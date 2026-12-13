"""No benchmark: exact argmax, buffer edges, update, stream lifetime stress."""
import gc
import json
import os
import torch
from .api import extension,Assigner,csr,update
from .common import OUT,configure,dump,sources,VARIANTS

@torch.no_grad()
def main():
    configure();op=extension();rows=[]
    for k in [1,3,19,128,129,1999,2000,2001]:
        s=torch.randn(35,k,device='cuda');s[0]=0;s[1]=-float('inf');s[2]=float('inf');s[3]=float('nan')
        if k>3:s[4,1]=float('nan');s[4,3]=float('nan')
        l=torch.full((41,),-123,device='cuda',dtype=torch.long);v=torch.full((41,),-123.,device='cuda')
        op.argmax_out(s,l,v,3);ev,el=s.max(1)
        assert torch.equal(l[3:38],el) and torch.allclose(v[3:38],ev,atol=0,rtol=0,equal_nan=True)
        assert bool((l[:3]==-123).all()) and bool((l[38:]==-123).all())
        rows.append(dict(test='argmax_edges_ties_nan_inf',k=k,pass_=True))
    for n,k,d,b in [(1,1,1,16),(65,137,33,16),(257,2000,512,64),(129,2000,768,64),(129,2000,960,64)]:
        x=torch.nn.functional.normalize(torch.randn(n,d,device='cuda'),dim=1).half();x[0]=0
        c=torch.nn.functional.normalize(torch.randn(k,d,device='cuda'),dim=1).half()
        single=Assigner(VARIANTS[2],b,k,x.device);dual=Assigner(VARIANTS[3],b,k,x.device)
        expected_l=[];expected_v=[]
        for lo in range(0,n,b):
            score=op.gemm(x[lo:lo+b],c);v,l=score.max(1);expected_l.append(l);expected_v.append(v)
        el=torch.cat(expected_l);ev=torch.cat(expected_v)
        for rep in range(4):
            for a in [single,dual]:
                l,v=a(x,c);assert torch.equal(l,el) and torch.equal(v,ev)
                del l,v
            # Reuse buffers after input modification produced by the parent stream.
            x.mul_(-1);el=[];ev=[]
            for lo in range(0,n,b):
                v,l=op.gemm(x[lo:lo+b],c).max(1);el.append(l);ev.append(v)
            el=torch.cat(el);ev=torch.cat(ev)
        rows.append(dict(test='single_dual_buffer_reuse',n=n,k=k,d=d,batch=b,pass_=True))
    # Nondefault owning stream and a partial final ping-pong slot.
    with torch.cuda.stream(torch.cuda.Stream()):
        x=torch.randn(4097,64,device='cuda').half();c=torch.randn(2000,64,device='cuda').half()
        a=Assigner(VARIANTS[3],4096,2000,x.device);l,v=a(x,c)
        for lo in [0,4096]:
            ev,el=op.gemm(x[lo:lo+4096],c).max(1)
            assert torch.equal(l[lo:lo+4096],el) and torch.equal(v[lo:lo+4096],ev)
    for n,k,d in [(17,9,31),(4097,16,513)]:
        x=torch.randn(n,d,device='cuda');labels=torch.arange(n,device='cuda')%(k-2);x[labels==0]=0
        old=torch.nn.functional.normalize(torch.randn(k,d,device='cuda'),dim=1)
        order,offsets,counts=csr(labels,k);z,h=update(x,labels,old)
        sums=torch.zeros_like(old).index_add_(0,labels,x);means=sums/counts.clamp_min(1)[:,None];norm=means.norm(dim=1)
        ref=torch.where(((counts>0)&(norm>0))[:,None],means/norm.clamp_min(1e-20)[:,None],old)
        assert torch.allclose(z,ref,atol=2e-5,rtol=0) and torch.equal(h,z.half())
        assert torch.equal(z[counts==0],old[counts==0]) and torch.equal(z[0],old[0])
        rows.append(dict(test='cuda_update_empty_zero_csr',n=n,k=k,d=d,pass_=True))
    torch.cuda.synchronize()
    result=dict(status='pass',records=rows,sources=sources(),gpu=torch.cuda.get_device_name(),pid=os.getpid())
    # Sanitizer reruns have separate artifacts and never replace primary evidence.
    dump(OUT/'setup'/os.environ.get('P3B_TEST_OUTPUT','UNIT_TESTS.json'),result)
    print('P3-B CUDA correctness passed')

if __name__=='__main__':main()
