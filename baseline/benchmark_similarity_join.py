"""Single-GPU directed kNN self-join, including index build and graph output.

Use TCR for --algorithm ours or --prepare-only, cuvs_env for cuVS methods.
Ground truth uses an independently sampled exact FP32 inner-product search on
the SAME normalized base vectors, not the dataset's external query GT files.
Large graph/GT artifacts belong in .cache/similarity_join, not in Git.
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def load_base(path, limit):
    path = Path(path)
    if path.suffix == '.npy':
        data = np.load(path, mmap_mode='r', allow_pickle=False)
        if data.ndim != 2 or data.dtype.kind != 'f':
            raise ValueError('Expected a two-dimensional floating-point NPY array')
    elif path.suffix == '.fbin':
        with path.open('rb') as f:
            n, d = np.fromfile(f, dtype='<i4', count=2)
        data = np.memmap(path, mode='r', dtype='<f4', offset=8, shape=(int(n), int(d)))
    elif path.suffix == '.fvecs':
        with path.open('rb') as f:
            d = int(np.fromfile(f, dtype='<i4', count=1)[0])
        n = path.stat().st_size // (4 * (d + 1))
        rows = np.memmap(path, mode='r', dtype='<i4', shape=(n, d + 1))
        if not np.all(rows[:, 0] == d):
            raise ValueError('Inconsistent fvecs row dimensions')
        data = rows[:, 1:].view('<f4')
    else:
        raise ValueError('Supported input formats: npy, fbin, fvecs')
    return np.array(data[:limit or len(data)], dtype=np.float32, order='C', copy=True)


def normalize(data):
    if not np.isfinite(data).all():
        raise ValueError('Non-finite input')
    norms = np.linalg.norm(data, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError('Cosine self-join requires nonzero vectors')
    return np.ascontiguousarray(data / norms, dtype=np.float32)


def fingerprint(data):
    return hashlib.sha256(memoryview(data)).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    temporary.replace(path)


def prepare_gt(data, args, digest):
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    sample = np.sort(np.random.default_rng(args.seed).choice(
        len(data), min(args.eval_queries, len(data)), replace=False))
    x = torch.from_numpy(data).cuda()
    ids, values = [], []
    torch.cuda.synchronize()
    start = time.perf_counter()
    # Small query tiles bound the temporary matrix to 128 * N FP32 elements.
    for begin in range(0, len(sample), 128):
        selected = torch.as_tensor(sample[begin:begin + 128], device='cuda')
        score = x[selected] @ x.T
        score[torch.arange(len(selected), device='cuda'), selected] = -torch.inf
        v, i = score.topk(args.k, dim=1)
        ids.append(i.cpu().numpy())
        values.append(v.cpu().numpy())
    torch.cuda.synchronize()
    metadata = dict(schema_version=1, metric='cosine_normalized_fp32_ip',
                    shape=list(data.shape), sha256_normalized_data=digest,
                    k=args.k, seed=args.seed, sample_size=len(sample),
                    exact_s=time.perf_counter() - start, torch=torch.__version__,
                    tf32=False, excludes_self=True)
    Path(args.gt).parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.gt, query_ids=sample, neighbors=np.concatenate(ids),
             scores=np.concatenate(values), metadata=json.dumps(metadata))
    print(json.dumps(metadata), flush=True)


def load_gt(args, data, digest):
    with np.load(args.gt, allow_pickle=False) as f:
        meta = json.loads(str(f['metadata']))
        if (meta['sha256_normalized_data'] != digest or meta['k'] != args.k
                or meta['shape'] != list(data.shape)):
            raise ValueError('Ground truth does not match dataset/limit/metric/k')
        return dict(meta=meta, query_ids=f['query_ids'], neighbors=f['neighbors'], scores=f['scores'])


def validate_graph(graph, n, k):
    """Full graph validity, independently of sampled recall; never count padding."""
    if graph.shape != (n, k):
        raise ValueError(f'Wrong graph shape {graph.shape}')
    invalid = int(np.count_nonzero((graph < 0) | (graph >= n)))
    self_edges = int(np.count_nonzero(graph == np.arange(n)[:, None]))
    duplicate = int(np.count_nonzero(np.diff(np.sort(graph, axis=1), axis=1) == 0))
    if invalid or self_edges or duplicate:
        raise ValueError(f'Invalid graph: out_of_range={invalid}, self={self_edges}, duplicates={duplicate}')
    return dict(edges=int(n * k), invalid_ids=invalid, self_edges=self_edges, duplicate_edges=duplicate)


def evaluate(graph, data, gt, k):
    sample = graph[gt['query_ids']].astype(np.int64)
    hits = (sample[:, :, None] == gt['neighbors'][:, None, :]).any(axis=2)
    per_query = hits.mean(axis=1)
    # Report near-tie tolerant distance quality separately from strict ID recall.
    scores = np.sum(data[gt['query_ids'], None, :] * data[sample], axis=2)
    tolerance = 2e-6
    acceptable = scores >= gt['scores'][:, -1, None] - tolerance
    return dict(recall_at_k=float(per_query.mean()),
                recall_sample_standard_error=float(per_query.std(ddof=1) / np.sqrt(len(per_query)))
                if len(per_query) > 1 else 0.0,
                distance_recall_at_k=float(acceptable.mean()),
                distance_recall_absolute_ip_tolerance=tolerance,
                eval_queries=len(sample))


class CuvsBackend:
    def __init__(self, data, args):
        import cupy as cp
        import cuvs
        from cuvs.common import Resources
        from cuvs.neighbors import cagra, nn_descent, ivf_flat, brute_force
        self.cp, self.args = cp, args
        self.modules = dict(cagra=cagra, nn_descent=nn_descent, ivf_flat=ivf_flat, brute_force=brute_force)
        self.resources = Resources()
        self.x = cp.asarray(data)
        self.sync()
        self.version = dict(cuvs=cuvs.__version__, cupy=cp.__version__)
        self.device = cp.cuda.runtime.getDeviceProperties(0)['name'].decode()
        self.detail = {}
        # One thread per query: filter self/invalid/duplicate IDs and select k.
        # Avoid many tiny CuPy launches dominating CAGRA's short batch searches.
        self.finalize = cp.RawKernel(r'''
        extern "C" __global__ void finalize_graph(
            const long long* ids, const float* distances, int* output,
            int rows, int width, int first, int n, int k) {
          int row = blockIdx.x * blockDim.x + threadIdx.x;
          if (row >= rows) return;
          for (int rank = 0; rank < k; ++rank) {
            float best = __int_as_float(0x7f800000);
            int best_id = -1;
            for (int col = 0; col < width; ++col) {
              long long id = ids[(long long)row * width + col];
              if (id < 0 || id >= n || id == first + row) continue;
              bool used = false;
              for (int previous = 0; previous < rank; ++previous)
                used |= output[(long long)row*k + previous] == id;
              float d = distances[(long long)row * width + col];
              if (!used && (d < best || (d == best && best_id >= 0 && id < best_id))) {
                best = d; best_id = (int)id;
              }
            }
            output[(long long)row*k + rank] = best_id;
          }
        }
        ''', 'finalize_graph')

    def sync(self):
        self.resources.sync()
        self.cp.cuda.runtime.deviceSynchronize()

    def build(self):
        a, m = self.args, self.modules[self.args.algorithm]
        if a.algorithm == 'cagra':
            params = dict(metric='sqeuclidean', graph_degree=a.graph_degree,
                          intermediate_graph_degree=a.intermediate_degree,
                          build_algo=a.cagra_build, nn_descent_niter=a.iterations)
            self.index = m.build(m.IndexParams(**params), self.x, resources=self.resources)
        elif a.algorithm == 'nn_descent':
            params = dict(metric='sqeuclidean', graph_degree=a.graph_degree,
                          intermediate_graph_degree=a.intermediate_degree,
                          max_iterations=a.iterations, return_distances=False, dist_comp_dtype='fp32')
            self.index = m.build(m.IndexParams(**params), self.x, resources=self.resources)
        elif a.algorithm == 'ivf_flat':
            params = dict(metric='sqeuclidean', n_lists=a.clusters,
                          kmeans_n_iters=a.kmeans_iters, kmeans_trainset_fraction=1.0)
            self.index = m.build(m.IndexParams(**params), self.x, resources=self.resources)
        else:
            params = dict(metric='sqeuclidean')
            self.index = m.build(self.x, resources=self.resources, **params)
        self.detail['build_params'] = params
        self.sync()

    def join(self, batch, knob, nrows=None):
        cp, a = self.cp, self.args
        n = len(self.x) if nrows is None else nrows
        out = np.empty((n, a.k), dtype=np.int32)
        m = self.modules[a.algorithm]
        if a.algorithm == 'nn_descent':
            # Retrieve the actual kNN graph, not CAGRA's pruned navigation graph.
            graph = self.index.graph
        for begin in range(0, n, batch):
            end = min(begin + batch, n)
            if a.algorithm == 'nn_descent':
                neighbors = cp.asarray(graph[begin:end]).astype(cp.int64)
                safe = cp.clip(neighbors, 0, len(self.x) - 1)
                dist = cp.sum((self.x[begin:end, None, :] - self.x[safe]) ** 2, axis=2)
            elif a.algorithm == 'cagra':
                dist, neighbors = m.search(m.SearchParams(itopk_size=knob, algo='auto'),
                                           self.index, self.x[begin:end], a.k + 1, resources=self.resources)
                self.resources.sync()
                neighbors, dist = cp.asarray(neighbors).astype(cp.int64), cp.asarray(dist)
            elif a.algorithm == 'ivf_flat':
                dist, neighbors = m.search(m.SearchParams(n_probes=knob), self.index,
                                           self.x[begin:end], a.k + 1, resources=self.resources)
                self.resources.sync()
                neighbors, dist = cp.asarray(neighbors).astype(cp.int64), cp.asarray(dist)
            else:
                dist, neighbors = m.search(self.index, self.x[begin:end], a.k + 1, resources=self.resources)
                self.resources.sync()
                neighbors, dist = cp.asarray(neighbors).astype(cp.int64), cp.asarray(dist)
            # cuVS resources use their own stream: synchronize before CuPy consumes results.
            self.resources.sync()
            chosen = cp.empty((end-begin, a.k), dtype=cp.int32)
            self.finalize(((end-begin+127)//128,), (128,),
                          (cp.ascontiguousarray(neighbors), cp.ascontiguousarray(dist), chosen,
                           np.int32(end-begin), np.int32(neighbors.shape[1]), np.int32(begin),
                           np.int32(len(self.x)), np.int32(a.k)))
            out[begin:end] = cp.asnumpy(chosen)
        self.sync()
        return out


class OursBackend:
    def __init__(self, data, args):
        import torch
        self.torch, self.args = torch, args
        torch.set_num_threads(8)
        torch.backends.cuda.matmul.allow_tf32 = False
        start = time.perf_counter()
        import integration_copy as integration
        import scann_indexing as partition
        from gemini_quantize import ExtendedRaBitQQuantizer
        self.integration, self.partition, self.quantizer_cls = integration, partition, ExtendedRaBitQQuantizer
        self.index_backend = getattr(args, 'index_backend', 'reference')
        if self.index_backend != 'reference':
            from baseline.index_build_kernels.optimized import load_extension
            load_extension()  # Compilation is reported separately from fresh build.
        self.compile_import_s = time.perf_counter() - start
        self.x = torch.from_numpy(data).cuda()
        self.sync()
        self.version = dict(torch=torch.__version__, cuda=torch.version.cuda)
        self.device = torch.cuda.get_device_name(0)
        self.detail = dict(compile_import_s=self.compile_import_s)

    def sync(self):
        self.torch.cuda.synchronize()

    def build(self):
        t, a = self.torch, self.args
        t.manual_seed(a.seed)
        start = time.perf_counter()
        # Always rebuild from this exact dataset; no free reuse of old index caches.
        centers, assignments, inverted, losses = self.partition.kmeans_anisotropic_memory_efficient(
            self.x, a.clusters, max_iters=a.kmeans_iters, T=0.1, backend=self.index_backend,
            **getattr(a, 'index_options', {}))
        self.sync()
        partition_s = time.perf_counter() - start
        print(f'Partition complete: {partition_s:.3f}s', flush=True)
        start = time.perf_counter()
        quantizer = self.quantizer_cls(self.x.shape[1], ex_bits=8, device='cuda', rounding_mode='floor')
        codes, scales, norms = quantizer.quantize_batch(
            self.x, centers, assignments, chunk_size=1000, num_candidates=128)
        self.sync()
        quantize_s = time.perf_counter() - start
        start = time.perf_counter()
        perm = t.argsort(assignments)
        self.p = quantizer.P.half()
        self.dim = quantizer.D
        self.centers = t.nn.functional.pad(centers.half(), (0, self.dim - centers.shape[1])) @ self.p
        self.codes, self.scales, self.norms = codes[perm], scales[perm].half(), norms[perm].half()
        self.ids, self.assignments = perm, assignments
        del inverted, losses
        self.sync()
        self.detail.update(partition_s=partition_s, quantize_s=quantize_s,
                           layout_s=time.perf_counter() - start,
                           index_backend=self.index_backend, index_options=getattr(a, 'index_options', {}),
                           build_params=dict(clusters=a.clusters, max_iters=a.kmeans_iters,
                                             T=0.1, seed=a.seed, bits_per_dim=8, rounding='floor',
                                             t_candidates=128, quantize_chunk=1000),
                           code_storage_bytes=self.codes.numel(),
                           auxiliary_storage_bytes=sum(v.numel()*v.element_size() for v in
                               [self.scales, self.norms, self.ids, self.assignments, self.centers, self.p]))

    def join(self, batch, knob, nrows=None):
        t, a = self.torch, self.args
        n = len(self.x) if nrows is None else nrows
        out = np.empty((n, a.k), dtype=np.int32)
        with t.no_grad():
            for begin in range(0, n, batch):
                end = min(begin + batch, n)
                ids, scores = self.integration.full_pipeline_search_from_raw_queries(
                    self.x[begin:end], self.dim, self.p, self.centers, self.codes,
                    self.scales, self.norms, self.ids, self.assignments,
                    top_c=knob, target_k=a.k + 1, num_clusters=a.clusters)
                invalid = (ids < 0) | (ids >= len(self.x)) | (ids == t.arange(begin, end, device='cuda')[:, None])
                scores = scores.masked_fill(invalid, -t.inf)
                values, order = scores.topk(a.k, dim=1)
                selected = t.gather(ids, 1, order)
                selected = t.where(t.isfinite(values), selected, -1)
                out[begin:end] = selected.cpu().numpy().astype(np.int32)
        self.sync()
        return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', required=True)
    p.add_argument('--limit', type=int, default=100000)
    p.add_argument('--algorithm', choices=['cagra', 'nn_descent', 'ivf_flat', 'brute_force', 'ours'], default='cagra')
    p.add_argument('--prepare-only', action='store_true')
    p.add_argument('--gt', required=True)
    p.add_argument('--output')
    p.add_argument('--k', type=int, default=10)
    p.add_argument('--eval-queries', type=int, default=1024)
    p.add_argument('--seed', type=int, default=100)
    p.add_argument('--batch-sizes', type=int, nargs='+', default=[1000, 10000])
    p.add_argument('--search-grid', type=int, nargs='+', default=[32, 64, 128, 256])
    p.add_argument('--graph-degree', type=int, default=32)
    p.add_argument('--intermediate-degree', type=int, default=64)
    p.add_argument('--iterations', type=int, default=20)
    p.add_argument('--cagra-build', default='nn_descent', choices=['nn_descent', 'ivf_pq', 'iterative_cagra_search'])
    p.add_argument('--clusters', type=int, default=2000)
    p.add_argument('--kmeans-iters', type=int, default=100)
    p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--save-graph', help='Optional .npy path for LAST configuration (outside tracked result directories)')
    args = p.parse_args()
    if not args.prepare_only and not args.output:
        p.error('--output is required for benchmarking')
    if min(args.batch_sizes) < 1 or args.repeats < 1 or args.k < 1:
        p.error('batch sizes, repeats, and k must be positive')
    if args.algorithm == 'ours' and args.k != 10:
        p.error('Ours self-join currently supports k=10 (kernel requests 11)')
    if args.output and Path(args.output).exists():
        p.error('Output exists; use a new path to preserve prior experiments')
    start = time.perf_counter()
    data = load_base(args.dataset, args.limit)
    load_s = time.perf_counter() - start
    start = time.perf_counter()
    data = normalize(data)
    normalize_s = time.perf_counter() - start
    if len(data) <= args.k:
        p.error('Need more than k vectors')
    digest = fingerprint(data)
    if args.prepare_only:
        prepare_gt(data, args, digest)
        return
    gt = load_gt(args, data, digest)
    record = dict(schema_version=1, task='directed_knn_self_join', metric='cosine',
                  started_at_utc=datetime.now(timezone.utc).isoformat(),
                  backend_metric='normalized_sqeuclidean' if args.algorithm != 'ours' else 'normalized_ip',
                  algorithm=args.algorithm, dataset=str(Path(args.dataset).resolve()),
                  num_vectors=len(data), dim=data.shape[1], k=args.k,
                  sha256_normalized_data=digest, ground_truth=gt['meta'],
                  command=sys.argv, python=sys.executable,
                  cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
                  git_commit=subprocess.check_output(['git','rev-parse','HEAD'], cwd=ROOT, text=True).strip(),
                  source_sha256={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest()
                                 for f in [Path(__file__).resolve(), ROOT/'integration_copy.py',
                                           ROOT/'scann_indexing.py', ROOT/'gemini_quantize.py']},
                  load_s=load_s, normalize_s=normalize_s, build_repeats=1,
                  timing_scope='resident normalized FP32 base -> build -> all N queries -> host int32 Nxk graph; excludes GT, validation, disk IO and JIT/import',
                  measurements=[], status='running')
    start = time.perf_counter()
    backend = OursBackend(data, args) if args.algorithm == 'ours' else CuvsBackend(data, args)
    record.update(backend_init_and_transfer_s=time.perf_counter()-start,
                  versions=backend.version, gpu=backend.device)
    # Initialize libraries and basic GPU execution before the timed cold index build.
    backend.sync()
    start = time.perf_counter()
    backend.build()
    backend.sync()
    build_s = time.perf_counter() - start
    record.update(build_s=build_s, build_details=backend.detail)
    write_json(args.output, record)
    print(f'{args.algorithm} build={build_s:.3f}s', flush=True)
    knobs = [0] if args.algorithm in ['nn_descent','brute_force'] else args.search_grid
    for batch in args.batch_sizes:
        for knob in knobs:
            backend.join(batch, knob, nrows=min(batch,len(data)))
            times = []
            for _ in range(args.repeats):
                backend.sync()
                start = time.perf_counter()
                graph = backend.join(batch, knob)
                backend.sync()
                times.append(time.perf_counter() - start)
            valid = validate_graph(graph, len(data), args.k)
            quality = evaluate(graph, data, gt, args.k)
            elapsed = statistics.median(times)
            row = dict(batch_size=batch, knob=knob,
                       knob_name={'cagra':'itopk_size','ours':'topc','ivf_flat':'n_probes'}.get(args.algorithm,'none'),
                       join_times_s=times, join_s=elapsed, build_s=build_s,
                       build_plus_join_s=build_s+elapsed, join_qps=len(data)/elapsed,
                       end_to_end_vectors_per_s=len(data)/(build_s+elapsed),
                       **quality, **valid)
            record['measurements'].append(row)
            write_json(args.output, record)
            print(f'batch={batch} knob={knob} join={elapsed:.3f}s total={build_s+elapsed:.3f}s recall={quality["recall_at_k"]:.5f}', flush=True)
    if args.save_graph:
        Path(args.save_graph).parent.mkdir(parents=True, exist_ok=True)
        np.save(args.save_graph, graph)
        record['last_graph_path'] = args.save_graph
    record['status']='complete'
    write_json(args.output, record)


if __name__ == '__main__':
    main()
