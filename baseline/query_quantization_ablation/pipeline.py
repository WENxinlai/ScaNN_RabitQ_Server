"""Same cluster-centric pipeline; raw FP16 and native RaBitQ representations."""
import time
from types import SimpleNamespace
import torch
import torch.nn.functional as F
import integration_copy as integration
from baseline.query_kernels.context import QueryIndexContext
from baseline.query_kernels.routing import prepare
from baseline.query_kernels.optimized import launch as quantized_launch
from baseline.index_build_kernels.quantize import FusedRaBitQQuantizer
from baseline.index_build_kernels.optimized import load_extension
from .kernel import launch as fp16_launch

STAGES = ['preprocess', 'coarse', 'bias_cast', 'index_metadata', 'task_routing', 'scan_wrapper', 'final_merge']


def backend(dataset, batch):
    return 'scan_v6_q32_alias' if dataset == 'T2I' else ('scan_v9_q32_t64' if batch == 1000 else 'scan_v8_q64_prefetch')


def build(x, centers, assignments):
    """One shared partition. Representation preparation timed separately, no clustering."""
    D = (x.shape[1]+63)//64*64
    load_extension().quantization_scores(torch.ones(2,D,device='cuda'),torch.ones(2,128,device='cuda'),127.)
    # Warm up QR/BLAS outside the preparation observation.
    warm = FusedRaBitQQuantizer(x.shape[1]); del warm
    torch.cuda.synchronize(); start=time.perf_counter()
    ids=torch.argsort(assignments)
    torch.cuda.synchronize(); order_s=time.perf_counter()-start
    start=time.perf_counter()
    raw=F.pad(x.half(),(0,D-x.shape[1]))[ids].contiguous()
    raw_centers=F.pad(centers.half(),(0,D-centers.shape[1])).contiguous()
    torch.cuda.synchronize(); fp16_s=time.perf_counter()-start
    start=time.perf_counter()
    quant=FusedRaBitQQuantizer(x.shape[1],ex_bits=8,device='cuda',rounding_mode='floor')
    codes,scales,norms=quant.quantize_batch(x,centers,assignments,chunk_size=1000,num_candidates=128,verbose=False)
    codes,scales,norms=codes[ids],scales[ids].half(),norms[ids].half()
    p=quant.P.half(); rotated_centers=raw_centers@p
    torch.cuda.synchronize(); quant_s=time.perf_counter()-start
    start=time.perf_counter();ctx=QueryIndexContext(assignments,ids,len(centers));torch.cuda.synchronize()
    ctx_s=time.perf_counter()-start
    return SimpleNamespace(dim=D, d=x.shape[1], centers=rotated_centers, raw_centers=raw_centers,
          codes=codes, scales=scales, norms=norms, p=p, ids=ids, assignments=assignments, raw=raw,
          context=ctx, dummy=torch.empty(0,device=x.device,dtype=torch.float16),
          prep=dict(shared_order_s=order_s,fp16_representation_s=fp16_s,quantized_representation_s=quant_s,context_s=ctx_s),
          integration=integration,torch=torch)


def metadata(b, cached):
    if cached:
        b.context.validate(b.assignments,b.ids,len(b.centers))
        return b.context.offsets,b.context.ids_i32
    counts=torch.bincount(b.assignments,minlength=len(b.centers))
    offsets=torch.cat([torch.zeros(1,device=counts.device,dtype=torch.long),counts.cumsum(0)]).int()
    return offsets,b.ids.int()


def operands(b,q,method):
    qh=integration.prepare_queries_half_padded(q,b.dim)
    return integration.rotate_queries(qh,b.p) if method=='quantized' else qh


def scan(b,method,backend_name,qr,offsets,ids,tasks,top_c,bias,profile=False):
    qids,ranks,ptrs,clusters,coarse=tasks
    if method=='fp16':
        return fp16_launch(backend_name,b.raw,offsets,qr,qids,ranks,ptrs,clusters,b.dummy,coarse,ids,top_c,profile)
    args=(b.codes,offsets,qr,qids,ranks,ptrs,clusters,b.scales,b.norms,bias,coarse,ids,top_c,len(qr),10)
    if profile:
        if backend_name.startswith('scan_v9'): from baseline.query_kernels.twowarp import launch
        elif backend_name.startswith('scan_v8'): from baseline.query_kernels.prefetch128 import launch
        else: from baseline.query_kernels.layout import launch
        return launch(backend_name,*args,profile=True)
    return quantized_launch(backend_name,*args)


def query(b,q,method,backend_name,c,cached,events=None,details=False):
    def mark(j):
        if events is not None: events[j].record()
    mark(0);qr=operands(b,q,method)
    mark(1)
    coarse=qr@(b.centers if method=='quantized' else b.raw_centers).T
    scores,clusters=coarse.topk(c,dim=1)
    mark(2)
    bias=(qr.sum(1,keepdim=True)*127.5).half() if method=='quantized' else b.dummy
    clusters,scores=clusters.int(),scores.float()
    mark(3);offsets,ids=metadata(b,cached)
    mark(4);tasks=prepare(clusters,scores,len(b.centers))
    mark(5);raw_scores,raw_ids=scan(b,method,backend_name,qr,offsets,ids,tasks,c,bias)
    mark(6);final_scores,order=raw_scores.topk(10,dim=1);final_ids=raw_ids.gather(1,order)
    mark(7)
    return (final_ids,final_scores,clusters) if details else (final_ids,final_scores)


def original(b,q,backend_name,c,cached):
    import os
    os.environ['RABITQ_QUERY_BACKEND']=backend_name
    os.environ['RABITQ_QUERY_ROUTING']='histogram'
    return integration.full_pipeline_search_from_raw_queries(q,b.dim,b.p,b.centers,b.codes,b.scales,b.norms,
            b.ids,b.assignments,c,10,len(b.centers),b.context if cached else None)
