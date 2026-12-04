"""Fixed-partition FP16 / 8-bit RaBitQ controls. GIST extends the v6 size guard."""
from pathlib import Path
from functools import lru_cache
import time,torch
from torch.utils.cpp_extension import load
from baseline.query_kernels.routing import prepare
from baseline.query_kernels.optimized import launch as rb_launch
from baseline.query_quantization_ablation.kernel import launch as fp_launch
from baseline.stpq.rabitq_quantization import FusedRaBitQQuantizer
HERE=Path(__file__).resolve().parent
@lru_cache(None)
def large(kind):
    return load(name='stpq_'+kind+'_960_v1',sources=[str(HERE/'baseline_bindings.cpp'),str(HERE/(kind+'_960.cu'))],extra_cflags=['-O3'],extra_cuda_cflags=['-O3','--use_fast_math'],verbose=False)

def backend(ds,nq):
    if ds=='SIFT':return 'scan_v9_q32_t64' if nq==1000 else 'scan_v8_q64_prefetch'
    return 'scan_v6_q32_alias'

@torch.no_grad()
def build(x,c,labels,kind):
    # Precompile outside the measured preparation (not an index-build benchmark).
    if kind=='rabitq':
        from baseline.stpq.rabitq_quantization import load_extension
        load_extension()
    torch.cuda.synchronize();start=time.perf_counter()
    order=torch.argsort(labels,stable=True);counts=torch.bincount(labels,minlength=len(c))
    offsets=torch.cat([torch.zeros(1,device=x.device,dtype=torch.long),counts.cumsum(0)]).int()
    idx=dict(centers=c,offsets=offsets,originals=order.int(),kind=kind,ds='')
    if kind=='fp16':idx['vectors']=x[order].half();idx['dummy']=torch.empty(0,device=x.device,dtype=torch.half)
    else:
        torch.manual_seed(100)
        quant=FusedRaBitQQuantizer(x.shape[1],ex_bits=8,device='cuda',rounding_mode='floor')
        parts=[quant.quantize_batch(x[st:st+32768],c,labels[st:st+32768],chunk_size=1000,num_candidates=128,verbose=False) for st in range(0,len(x),32768)]
        codes,scales,norms=[torch.cat([part[j] for part in parts]) for j in range(3)]
        del parts
        # A database vector identical to its center has zero residual. Its
        # correction is exactly zero; 1/0 from native encoder would yield NaN.
        zero = norms == 0
        scales = torch.where(zero, torch.zeros_like(scales), scales)
        if not bool((torch.isfinite(scales.half()) & torch.isfinite(norms.half())).all()):
            raise ValueError('Non-finite nonzero-residual RaBitQ metadata')
        idx['zero_residual_count'] = int(zero.sum())
        idx.update(codes=codes[order].contiguous(),scales=scales[order].half(),norms=norms[order].half(),p=quant.P.half().contiguous())
    torch.cuda.synchronize();return idx,time.perf_counter()-start

@torch.no_grad()
def search(idx,q,top_c):
    be=backend(idx['ds'],len(q));qh=q.half()
    if idx['kind']=='rabitq':
        qh=qh@idx['p'];bias=(qh.sum(1,keepdim=True)*127.5).half()
    # Identical FP32 routing and center correction to the offline v2 experiment.
    vals,cl=(q@idx['centers'].T).topk(top_c,dim=1,sorted=True)
    qi,ra,ptr,clusters,cs=prepare(cl.int().contiguous(),vals.contiguous(),len(idx['centers']))
    if idx['kind']=='fp16':
        dummy=idx['dummy']
        if q.shape[1]>512:
            out=large('full_fp16').launch_query_tiles(idx['vectors'],idx['offsets'],qh,qi,ra,ptr,clusters,dummy,dummy,dummy,cs,idx['originals'],top_c,len(q),0,32,False,True)
        else:out=fp_launch(be,idx['vectors'],idx['offsets'],qh,qi,ra,ptr,clusters,dummy,cs,idx['originals'],top_c)
    else:
        args=(idx['codes'],idx['offsets'],qh,qi,ra,ptr,clusters,idx['scales'],idx['norms'],bias,cs,idx['originals'],top_c,len(q))
        out=large('rabitq').launch_query_tiles(*args,0,32,False,True) if q.shape[1]>512 else rb_launch(be,*args,10)
    scores,ids=out[:2]
    scores=scores.reshape(len(q),-1);ids=ids.reshape(len(q),-1)
    s,i=scores.topk(10,dim=1);return ids.gather(1,i),s,{}
