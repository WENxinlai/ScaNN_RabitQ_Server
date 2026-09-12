"""GGNN author implementation under the same all-base self-join protocol.

Use run_ggnn_join.sh after installing GGNN into the ignored project cache.
Shared data, GT, graph validation and recall routines match the cuVS runner.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

import numpy as np
import torch
import ggnn

from benchmark_similarity_join import (ROOT, load_base, normalize, fingerprint,
                                       load_gt, validate_graph, evaluate, write_json)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', required=True)
    p.add_argument('--limit', type=int, default=100000)
    p.add_argument('--gt', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--k', type=int, default=10)
    p.add_argument('--batch-sizes', type=int, nargs='+', default=[1000, 10000])
    p.add_argument('--tau-grid', type=float, nargs='+', default=[.2, .4, .6, .8, 1., 1.5, 2.])
    p.add_argument('--graph-degree', type=int, default=32)
    p.add_argument('--tau-build', type=float, default=.5)
    p.add_argument('--refinement-iterations', type=int, default=2)
    p.add_argument('--max-iterations', type=int, default=400)
    p.add_argument('--repeats', type=int, default=3)
    args = p.parse_args()
    if Path(args.output).exists():
        p.error('Output exists; choose a new path')
    if min(args.batch_sizes) < 1 or args.repeats < 1 or args.k < 1:
        p.error('batch sizes, repeats and k must be positive')
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    ggnn.set_log_level(-1)
    start = time.perf_counter()
    data = load_base(args.dataset, args.limit)
    load_s = time.perf_counter()-start
    start = time.perf_counter()
    data = normalize(data)
    normalize_s = time.perf_counter()-start
    if len(data) <= args.k:
        p.error('Need more than k vectors')
    digest = fingerprint(data)
    gt = load_gt(args, data, digest)
    start = time.perf_counter()
    x = torch.from_numpy(data).cuda()
    index = ggnn.GGNN()
    index.set_base(x)
    index.set_return_results_on_gpu(True)
    torch.cuda.synchronize()
    setup_s = time.perf_counter()-start
    params = dict(k_build=args.graph_degree, tau_build=args.tau_build,
                  refinement_iterations=args.refinement_iterations)
    start = time.perf_counter()
    index.build(**params, measure=ggnn.DistanceMeasure.Euclidean)
    torch.cuda.synchronize()
    build_s = time.perf_counter()-start
    source = ROOT/'.cache/similarity_join/ggnn-src'
    record = dict(schema_version=1, task='directed_knn_self_join', metric='cosine',
                  backend_metric='normalized_sqeuclidean', algorithm='ggnn',
                  started_at_utc=datetime.now(timezone.utc).isoformat(),
                  dataset=str(Path(args.dataset).resolve()), num_vectors=len(data),
                  dim=data.shape[1], k=args.k, sha256_normalized_data=digest,
                  ground_truth=gt['meta'], command=sys.argv, python=sys.executable,
                  cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
                  gpu=torch.cuda.get_device_name(0),
                  versions=dict(torch=torch.__version__, cuda=torch.version.cuda,
                                ggnn=getattr(ggnn, '__version__', 'unknown'),
                                ggnn_commit=subprocess.check_output(['git','-C',str(source),'rev-parse','HEAD'], text=True).strip(),
                                ggnn_build_config_sha256=hashlib.sha256((source/'pyproject.toml').read_bytes()).hexdigest(),
                                ggnn_build_config_changes='-j4; CMAKE_POLICY_VERSION_MINIMUM=3.5; TORCH_CUDA_ARCH_LIST=7.0'),
                  git_commit=subprocess.check_output(['git','rev-parse','HEAD'], cwd=ROOT, text=True).strip(),
                  source_sha256={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest()
                                 for f in [Path(__file__).resolve(), ROOT/'baseline/benchmark_similarity_join.py']},
                  load_s=load_s, normalize_s=normalize_s, backend_init_and_transfer_s=setup_s,
                  build_repeats=1, build_s=build_s,
                  build_details=dict(build_params=params, max_search_iterations=args.max_iterations,
                                     verbose_logging=False),
                  timing_scope='resident normalized FP32 base -> build -> all N queries -> host int32 Nxk graph; excludes GT, validation, disk IO and imports',
                  measurements=[], status='running')
    write_json(args.output, record)
    print(f'ggnn build={build_s:.3f}s', flush=True)

    def join(batch, tau, nrows=None):
        n = len(data) if nrows is None else nrows
        out = np.empty((n, args.k), dtype=np.int32)
        for begin in range(0, n, batch):
            end = min(n, begin+batch)
            ids, dist = index.query(x[begin:end], k_query=args.k+1, tau_query=tau,
                                   max_iterations=args.max_iterations,
                                   measure=ggnn.DistanceMeasure.Euclidean)
            # GGNN uses its own CUDA stream. Synchronize before torch consumes output.
            torch.cuda.synchronize()
            ids = torch.as_tensor(ids, device='cuda')
            dist = torch.as_tensor(dist, device='cuda')
            invalid = (ids < 0) | (ids >= len(data)) | (ids == torch.arange(begin,end,device='cuda')[:,None])
            dist = dist.masked_fill(invalid, torch.inf)
            values, order = dist.topk(args.k, largest=False, dim=1)
            selected = ids.gather(1, order)
            selected = torch.where(torch.isfinite(values), selected, -1)
            out[begin:end] = selected.cpu().numpy().astype(np.int32)
        torch.cuda.synchronize()
        return out

    with torch.no_grad():
        for batch in args.batch_sizes:
            for tau in args.tau_grid:
                join(batch, tau, nrows=min(batch,len(data)))
                times = []
                for _ in range(args.repeats):
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    graph = join(batch, tau)
                    times.append(time.perf_counter()-start)
                elapsed = statistics.median(times)
                row = dict(batch_size=batch, knob=tau, knob_name='tau_query',
                           join_times_s=times, join_s=elapsed, build_s=build_s,
                           build_plus_join_s=build_s+elapsed, join_qps=len(data)/elapsed,
                           end_to_end_vectors_per_s=len(data)/(build_s+elapsed),
                           **validate_graph(graph, len(data), args.k),
                           **evaluate(graph, data, gt, args.k))
                record['measurements'].append(row)
                write_json(args.output, record)
                print(f'batch={batch} tau={tau} join={elapsed:.3f}s recall={row["recall_at_k"]:.5f}', flush=True)
    record['status'] = 'complete'
    write_json(args.output, record)


if __name__ == '__main__':
    main()
