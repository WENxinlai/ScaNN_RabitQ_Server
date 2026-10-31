"""Fresh Ours raw-SIFT squared-L2 self-join, host input to full host output.

Partition a normalized copy; encode raw/512 vectors. No cosine score is used
as a substitute for L2. Query workspace, self filtering, exact reranking,
and output transfer are included in the complete task time.
"""
import time
import numpy as np
import torch
from . import l2_scan


def synchronize():
    torch.cuda.synchronize()


def prepare_modules():
    """Imports/JIT only; call before the timed task."""
    import scann_indexing
    from baseline.index_build_kernels.optimized import load_extension
    from baseline.query_kernels import routing
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    load_extension()
    routing.extension()
    l2_scan.extension(32)
    l2_scan.extension(64)


@torch.no_grad()
def build(raw, clusters=2000, iterations=100):
    import scann_indexing as partition
    from baseline.index_build_kernels.quantize import FusedRaBitQQuantizer
    from baseline.query_kernels.context import QueryIndexContext
    if raw.dtype != torch.float32 or raw.ndim != 2 or raw.shape[1] != 128:
        raise ValueError('This adapter is restricted to raw FP32 SIFT D128')
    torch.manual_seed(100)
    synchronize(); begin = time.perf_counter()
    normalized = torch.nn.functional.normalize(raw, dim=1)
    scaled = raw / 512.0
    centers, assignments, inverted, losses = partition.kmeans_anisotropic_memory_efficient(
        normalized, clusters, max_iters=iterations, T=0.1, tol=1e-5,
        backend='cuda_cached', batch_size=16384, cluster_tile=clusters,
        solve_batch=128, refresh_interval=20)
    del normalized, inverted, losses
    synchronize(); clustered = time.perf_counter()
    quantizer = FusedRaBitQQuantizer(128, ex_bits=8, device='cuda', rounding_mode='floor')
    codes, scales, norms = quantizer.quantize_batch(scaled, centers, assignments,
        chunk_size=1000, num_candidates=128)
    synchronize(); quantized = time.perf_counter()
    order = torch.argsort(assignments)
    p = quantizer.P.half()
    context = QueryIndexContext(assignments, order, clusters)
    index = dict(raw=raw, scaled=scaled, p=p, centers=centers.half() @ p,
        center_half_normsq=centers.square().sum(1)*0.5,
        codes=codes[order], scales=scales[order].half(), norms=norms[order].half(),
        context=context, db_half_normsq=(scaled.square().sum(1)*0.5)[order],
        clusters=clusters)
    synchronize(); ended = time.perf_counter()
    return index, dict(partition_and_input_prepare_s=clustered-begin,
        quantize_s=quantized-clustered, layout_and_static_s=ended-quantized,
        build_s=ended-begin)


@torch.no_grad()
def rerank(raw, row_ids, candidates, k=10):
    """Exact raw integer SIFT L2, deterministic distance/ID tie order."""
    ids = candidates.long().sort(dim=1).values
    invalid = (ids < 0) | (ids >= len(raw)) | (ids == row_ids[:,None])
    invalid[:,1:] |= ids[:,1:] == ids[:,:-1]
    safe = ids.clamp(0,len(raw)-1)
    distances = (raw[safe]-raw[row_ids.long(),None,:]).square().sum(2)
    # Integer SIFT sum fits FP32 exactly; distance <2**24, ID <2**32.
    keys = (distances.long() << 32) | safe
    keys.masked_fill_(invalid, torch.iinfo(torch.int64).max)
    order = keys.argsort(dim=1)[:,:k]
    bad = invalid.gather(1,order)
    return ids.gather(1,order).masked_fill(bad,-1), distances.gather(1,order).masked_fill(bad,torch.inf)


@torch.no_grad()
def query(index, row_ids, top_c, qtile, return_debug=False):
    from baseline.query_kernels import routing
    if not 1 <= top_c <= index['clusters']:
        raise ValueError('top_c must lie within the fixed partition count')
    qr = index['scaled'][row_ids.long()].half() @ index['p']
    coarse = (qr @ index['centers'].T).float()
    # Selection uses L2 to centers; residual scoring needs the pure inner
    # product term, otherwise the center norm would be subtracted twice.
    selected = (coarse-index['center_half_normsq']).topk(top_c,dim=1).indices
    pure_coarse = coarse.gather(1, selected).contiguous()
    bias = (qr.sum(dim=1,keepdim=True)*127.5).half()
    qids, ranks, ptrs, clusters, sorted_scores = routing.prepare(selected.int(), pure_coarse, index['clusters'])
    context = index['context']
    scores, ids = l2_scan.launch(qtile,index['codes'],context.offsets,qr,
        qids,ranks,ptrs,clusters,index['scales'],index['norms'],bias,sorted_scores,
        context.ids_i32,index['db_half_normsq'],row_ids,top_c)
    # Local top-10 truncation remains part of the approximation. Increasing
    # top_c does not remove this loss; report measured recall without guarantees.
    order = scores.topk(min(64, scores.shape[1]),dim=1).indices
    candidates = ids.gather(1,order)
    result = rerank(index['raw'],row_ids,candidates)
    if return_debug:
        return (*result,dict(local_scores=scores,local_ids=ids,candidates=candidates,
            qr=qr,bias=bias,selected=selected,pure_coarse=pure_coarse))
    return result


@torch.no_grad()
def run_task(x, batch, top_c, clusters=2000, iterations=100):
    # File IO, GT, JIT are outside; every other task-specific preparation is in.
    synchronize(); begin = time.perf_counter()
    raw = torch.from_numpy(x).cuda()
    synchronize(); uploaded = time.perf_counter()
    index, detail = build(raw,clusters,iterations)
    synchronize(); built = time.perf_counter()
    output = np.empty((len(x),10),dtype=np.int64)
    distances = np.empty((len(x),10),dtype=np.float32)
    for start in range(0,len(x),batch):
        rows = torch.arange(start,min(start+batch,len(x)),device='cuda',dtype=torch.int32)
        ids, ds = query(index,rows,top_c,32 if batch <= 1000 else 64)
        output[start:start+len(rows)] = ids.cpu().numpy()
        distances[start:start+len(rows)] = ds.cpu().numpy()
    synchronize(); ended = time.perf_counter()
    detail.update(total_s=ended-begin,input_upload_s=uploaded-begin,
        all_query_completion_output_s=ended-built, batch=batch,top_c=top_c,
        clusters=clusters,kmeans_max_iterations=iterations,metric='raw_sift_squared_L2',
        scale=512,seed=100,local_k=10,global_rerank_candidates=64,
        output_complete=bool((output>=0).all()))
    return output,distances,detail
