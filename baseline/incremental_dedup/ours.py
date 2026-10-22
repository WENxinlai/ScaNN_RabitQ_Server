"""Persistent historical index and timed host-Q -> host-delete decisions."""
import argparse
import os
from pathlib import Path
import time
import traceback
from types import SimpleNamespace
import numpy as np
from baseline.incremental_dedup.common import (Monitor, normalize, precision, write_json, source_manifest)

BACKENDS = {'LAION': 'scan_v7_q32_prefetch', 'T2I': 'scan_v6_q32_alias', 'SIFT': 'scan_v9_q32_t64'}


def verify_candidates(base, query, ids, tau):
    """Filter sentinels BEFORE gather; final decisions only use FP32 originals."""
    import torch
    valid = (ids >= 0) & (ids < len(base))
    safe = torch.where(valid, ids, 0).long()
    scores = (base[safe].float() * query[:, None, :].float()).sum(-1)
    scores = scores.masked_fill(~valid, -torch.inf)
    best, arg = scores.max(1)
    witness = ids.gather(1, arg[:, None]).squeeze(1)
    witness = torch.where(torch.isfinite(best), witness, -1)
    return best >= tau, best, witness


class OursRunner:
    def __init__(self, base, dataset, clusters=2000, iterations=100):
        import torch
        from baseline.benchmark_similarity_join import OursBackend
        from baseline.query_kernels.context import QueryIndexContext
        precision()
        self.dataset = dataset
        args = SimpleNamespace(seed=100, clusters=clusters, kmeans_iters=iterations,
            index_backend='cuda_cached', quantize_backend='fused',
            index_options=dict(batch_size=16384, cluster_tile=clusters, solve_batch=128, refresh_interval=20))
        # Existing backend initialization includes import/JIT and original S upload.
        start = time.perf_counter()
        self.b = OursBackend(base, args)
        self.b.sync()
        init_s = time.perf_counter() - start
        start = time.perf_counter(); self.b.build(); self.b.sync()
        build_s = time.perf_counter() - start
        start = time.perf_counter()
        self.context = QueryIndexContext(self.b.assignments, self.b.ids, clusters)
        self.b.sync()
        self.preparation = dict(init_including_import_jit_upload_s=init_s, build_s=build_s,
            static_context_s=time.perf_counter() - start, context_bytes=self.context.allocated_bytes,
            original_vectors_location='GPU FP32; host source separately retained',
            original_vectors_gpu_bytes=self.b.x.numel() * self.b.x.element_size(),
            original_vectors_host_bytes=int(base.nbytes), details=self.b.detail)

    def configure(self, batch, reference=False):
        if reference:
            os.environ['RABITQ_QUERY_BACKEND'] = 'reference'
            os.environ['RABITQ_QUERY_ROUTING'] = 'reference'
        else:
            backend = BACKENDS[self.dataset]
            if self.dataset == 'SIFT' and batch >= 10000:
                backend = 'scan_v8_q64_prefetch'
            os.environ['RABITQ_QUERY_BACKEND'] = backend
            os.environ['RABITQ_QUERY_ROUTING'] = 'histogram'
        cached = self.dataset == 'SIFT' or (self.dataset == 'LAION' and batch <= 1000)
        return self.context if cached else None

    def query(self, host_query, top_c, tau, reference=False, profile=False):
        import torch
        b = self.b
        ctx = self.configure(len(host_query), reference)
        b.sync()
        events = [torch.cuda.Event(enable_timing=True) for _ in range(5)] if profile else None
        start = time.perf_counter()
        if events: events[0].record()
        q = torch.from_numpy(host_query).cuda()
        if events: events[1].record()
        ids, approx = b.integration.full_pipeline_search_from_raw_queries(
            q, b.dim, b.p, b.centers, b.codes, b.scales, b.norms, b.ids, b.assignments,
            top_c=top_c, target_k=10, num_clusters=b.args.clusters, query_context=ctx)
        if events: events[2].record()
        flags, scores, witness = verify_candidates(b.x, q, ids, tau)
        if events: events[3].record()
        flags_cpu = flags.cpu().numpy()
        if events: events[4].record()
        b.sync()
        elapsed = time.perf_counter() - start
        if events:
            self.last_profile = dict(zip(['q_upload_ms', 'query_pipeline_ms', 'fp32_rerank_decision_ms', 'flags_download_ms'],
                [events[i].elapsed_time(events[i+1]) for i in range(4)]))
        # Diagnostics are deliberately outside request timing, not used to obtain flags.
        return flags_cpu, elapsed, (ids, approx, scores, witness)


def smoke(output):
    import torch
    output.mkdir(parents=True, exist_ok=False)
    r = dict(status='running', kind='candidate_and_batch100_correctness',
             source_sha256=source_manifest(), cases=[])
    try:
        with Monitor(output / 'GPU.jsonl'):
            precision()
            base = torch.eye(4, device='cuda')
            ids = torch.tensor([[-1, 4], [0, -1]], device='cuda')
            flags, scores, witnesses = verify_candidates(base, base[:2], ids, .95)
            assert flags.tolist() == [False, False] and witnesses[0] == -1
            assert torch.isneginf(scores[0])
            for dataset, dim in [('SIFT', 128), ('T2I', 200), ('LAION', 512)]:
                rng = np.random.default_rng(100)
                x = normalize(rng.normal(size=(2048, dim)))
                q = normalize(rng.normal(size=(100, dim)))
                q[:10] = x[:10]
                runner = OursRunner(x, dataset, clusters=64, iterations=2)
                for c in [1, 2, 4, 8, 16, 32, 64]:
                    expected, _, a = runner.query(q, c, .95, reference=True)
                    actual, _, b = runner.query(q, c, .95)
                    assert torch.equal(a[0], b[0]), (dataset, c, 'IDs differ')
                    assert torch.equal(a[1], b[1]), (dataset, c, 'scores differ')
                    assert np.array_equal(expected, actual)
                    valid = (b[0] >= 0) & (b[0] < len(x))
                    assert valid.all()
                    r['cases'].append(dict(dataset=dataset, dim=dim, batch=100, top_c=c,
                                           ids_equal=True, scores_equal=True, decisions_equal=True))
                del runner, a, b
                torch.cuda.empty_cache()
            r.update(status='passed', invalid_candidates_masked=True)
    except BaseException:
        r.update(status='failed', traceback=traceback.format_exc())
        raise
    finally:
        write_json(output / 'VALIDATION.json', r)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    smoke(p.parse_args().output)
