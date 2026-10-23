"""Diagnostic replay of current query stages; production kernels remain unchanged."""
from contextlib import contextmanager, nullcontext
import os

STAGES = ['preprocess', 'coarse', 'bias_cast', 'index_metadata',
          'task_routing', 'scan_wrapper', 'final_merge']


@contextmanager
def query_config(backend, routing):
    values = {'RABITQ_QUERY_BACKEND': backend, 'RABITQ_QUERY_ROUTING': routing}
    previous = {k: os.environ.get(k) for k in values}
    os.environ.update(values)
    try:
        yield
    finally:
        for k, v in previous.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def replay(b, q, top_c, backend, routing, context=None, events=None,
           annotate=False, metadata=False, scan_launcher=None):
    """IDs/scores must match full_pipeline_search_from_raw_queries exactly.

    Events measure stream intervals, including CPU launch gaps. scan_wrapper
    includes allocations, initialization and query-tile expansion, not just scan.
    Metadata is collected AFTER the final boundary, never used as formal timing.
    The independent ID cast is grouped with index metadata in this diagnostic
    replay; in production reference routing it is issued after task sorting.
    """
    from baseline.query_kernels.optimized import launch
    from baseline.query_kernels.routing import prepare
    t, i = b.torch, b.integration
    nc, nq = b.centers.shape[0], q.shape[0]

    def boundary(n):
        if events is not None:
            events[n].record()

    def label(n):
        return t.profiler.record_function('advantage/' + STAGES[n]) if annotate else nullcontext()

    boundary(0)
    with label(0):
        qr = i.rotate_queries(i.prepare_queries_half_padded(q, b.dim), b.p)
    boundary(1)
    with label(1):
        coarse = t.mm(qr, b.centers.T)
        top_scores, top_ids = t.topk(coarse, top_c, dim=1)
    boundary(2)
    with label(2):
        bias = (qr.sum(dim=1, keepdim=True) * 127.5).half()
        top_ids, top_scores = top_ids.int(), top_scores.float()
    boundary(3)
    with label(3):
        if context is None:
            counts = t.bincount(b.assignments, minlength=nc)
            offsets = t.cat([t.zeros(1, device=q.device, dtype=t.long), counts.cumsum(0)]).int()
            ids_i = b.ids.int()
        else:
            context.validate(b.assignments, b.ids, nc)
            counts, offsets, ids_i = context.counts, context.offsets, context.ids_i32
    boundary(4)
    with label(4):
        if routing == 'histogram':
            qids, ranks, ptrs, clusters, sorted_scores = prepare(top_ids, top_scores, nc)
        elif routing == 'reference':
            flat_ids = top_ids.view(-1)
            flat_qids = t.arange(nq, device=q.device).unsqueeze(1).repeat(1, top_c).view(-1)
            flat_scores = top_scores.view(-1)
            flat_ranks = t.arange(top_c, device=q.device).unsqueeze(0).repeat(nq, 1).view(-1)
            sorted_ids, perm = t.sort(flat_ids)
            qids, ranks = flat_qids[perm], flat_ranks[perm]
            sorted_scores = flat_scores[perm].contiguous()
            clusters, task_counts = t.unique_consecutive(sorted_ids, return_counts=True)
            ptrs = t.zeros(clusters.size(0)+1, device=q.device, dtype=t.int32)
            ptrs[1:] = t.cumsum(task_counts, dim=0)
            qids, ranks, clusters = qids.int(), ranks.int(), clusters.int()
        else:
            raise ValueError(routing)
    boundary(5)
    with label(5):
        args = (b.codes, offsets, qr, qids, ranks, ptrs, clusters,
                b.scales, b.norms, bias, sorted_scores, ids_i, top_c, nq, 10)
        if scan_launcher is not None:
            raw_scores, raw_ids = scan_launcher(*args)
        else:
            raw_scores, raw_ids = i.module.launch_fused(*args) if backend == 'reference' else launch(backend, *args)
    boundary(6)
    with label(6):
        scores, indices = raw_scores.topk(10, dim=1)
        ids = t.gather(raw_ids, 1, indices)
    boundary(7)
    work = None
    if metadata:
        tc = t.bincount(top_ids.long().flatten(), minlength=nc)
        qt = 32 if 'q32' in backend else 64
        tiles = (tc + qt - 1) // qt
        sizes = counts[top_ids.long()].sum(1)
        pairs = int((tc*counts).sum())
        nonempty = counts > 0
        live_tiles = int(tiles[nonempty].sum())
        padded = int((((tc+15)//16)*16*((counts+15)//16)*16).sum())
        work = dict(query_cluster_pairs=nq*top_c,
                    active_clusters=int((tc>0).sum()),
                    queried_empty_clusters=int(((tc>0)&~nonempty).sum()),
                    query_tile_size=qt, nonempty_scan_tiles=live_tiles,
                    query_tile_utilization=float(tc[nonempty].sum())/(live_tiles*qt) if live_tiles else None,
                    useful_dot_products=pairs, padded_wmma_dot_products=padded,
                    wmma_useful_fraction=pairs/padded if padded else None,
                    scanned_vectors_per_query_mean=float(sizes.float().mean()),
                    scanned_vectors_per_query_max=int(sizes.max()),
                    scanned_vectors_per_query=sizes.cpu().tolist(),
                    queries_per_cluster=tc.cpu().tolist(), vectors_per_cluster=counts.cpu().tolist(),
                    candidate_code_load_bytes_logical=int((tiles*counts).sum())*b.dim,
                    intermediate_score_id_bytes=nq*top_c*10*8,
                    top_cluster_ids=top_ids.cpu().tolist(),
                    note='Logical loads before cache; not measured DRAM bytes. Counters collected outside timed region.')
    return ids, scores, work
