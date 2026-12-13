"""Correctness-only CUDA tests; no performance measurements."""
import json
import torch
from .api import extension,csr,update


@torch.no_grad()
def main():
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
    torch.manual_seed(100)
    op=extension();records=[]
    for n,k,d in [(1,1,1),(17,19,31),(33,129,65),(65,137,33),(64,2000,512),(32,2000,768),(32,2000,960)]:
        x=torch.nn.functional.normalize(torch.randn(n,d,device='cuda'),dim=1).half()
        c=torch.nn.functional.normalize(torch.randn(k,d,device='cuda'),dim=1).half()
        x[0]=0
        ref=x.float()@c.float().T
        scores=op.gemm(x,c);labels,values=op.assign(x,c)
        expected,ids=ref.max(1)
        gemm_error=float((scores-ref).abs().max());assign_error=float((values-expected).abs().max())
        excess=float((expected-ref.gather(1,labels[:,None]).squeeze(1)).max())
        assert gemm_error<2e-5 and assign_error<2e-5 and excess<2e-5
        assert int(labels[0])==0 and float(values[0])==0
        records.append(dict(test='assignment',n=n,k=k,d=d,gemm_error=gemm_error,max_score_error=assign_error,max_selection_excess=excess))
    # Exact equal-center ties must prefer the earliest center across tile boundaries.
    x=torch.ones(65,32,device='cuda',dtype=torch.half)
    c=torch.ones(257,32,device='cuda',dtype=torch.half)
    labels,values=op.assign(x,c)
    assert bool((labels==0).all()) and bool((values==32).all())
    records.append(dict(test='ties_across_tiles',status='pass'))
    for n,k,d in [(17,9,31),(4097,16,513),(4097,16,960)]:
        x=torch.randn(n,d,device='cuda');labels=torch.arange(n,device='cuda')%max(k-2,1)
        x[labels==0]=0
        old=torch.nn.functional.normalize(torch.randn(k,d,device='cuda'),dim=1)
        order,offsets,counts=csr(labels,k)
        assert torch.equal(order.sort().values,torch.arange(n,device='cuda'))
        assert torch.equal(counts,torch.bincount(labels,minlength=k))
        assert int(offsets[-1])==n
        result,half=update(x,labels,old)
        sums=torch.zeros_like(old).index_add_(0,labels,x)
        means=sums/counts.clamp_min(1)[:,None];norms=means.norm(dim=1)
        expected=torch.where(((counts>0)&(norms>0))[:,None],means/norms.clamp_min(1e-20)[:,None],old)
        error=float((result-expected).abs().max());assert error<2e-5
        assert torch.equal(half,result.half())
        assert torch.equal(result[counts==0],old[counts==0])
        assert torch.equal(result[0],old[0])
        records.append(dict(test='update_empty_zero_and_edges',n=n,k=k,d=d,max_error=error))
    # Stream correctness: cuBLAS, custom kernels and CSR must share current stream.
    with torch.cuda.stream(torch.cuda.Stream()):
        x=torch.randn(35,64,device='cuda').half();c=torch.randn(67,64,device='cuda').half()
        y=op.gemm(x,c);l,v=op.assign(x,c)
        ref=x.float()@c.float().T
        assert float((y-ref).abs().max())<1e-4
        assert float((v-ref.max(1).values).abs().max())<1e-4
    torch.cuda.synchronize()
    from .common import OUT,dump,sources
    result=dict(status='pass',records=records,sources=sources(),gpu=torch.cuda.get_device_name())
    dump(OUT/'setup/UNIT_TESTS.json',result)
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
