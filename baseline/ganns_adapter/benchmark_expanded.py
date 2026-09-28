"""GANNS stage-1 follow-up: fixed NSW graph, expanded M/e search budget."""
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark_similarity_join import ROOT, fingerprint, write_json
from benchmark_anns_confirmed import recall, measure
from resident import CACHE, GannsNSW
from benchmark import dataset

OUT = ROOT / 'V100' / 'anns_ganns_expanded'
M_VALUES = (32, 64, 128, 256, 512)
E_VALUES = (1, 2, 4, 8, 16, 32, 64, 128, 256, 384, 512)
PARAMS = tuple((M, e) for M in M_VALUES for e in E_VALUES if e <= M)


def write_graph(path, graph):
    graph = np.ascontiguousarray(graph, dtype=np.int32)
    n, degree = graph.shape
    bits = int(np.log2(degree))
    assert 1 << bits == degree
    np.concatenate((np.asarray([n, bits], dtype=np.int32), graph.ravel())).tofile(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', choices=('T2I', 'LAION'), required=True)
    parser.add_argument('--gpu', default=os.environ.get('CUDA_VISIBLE_DEVICES', '0'))
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f'{args.dataset}.json'
    if out.exists():
        raise FileExistsError(out)
    x, q, gt, meta = dataset(args.dataset)
    report = dict(
        status='running', stage='search_budget_expansion', algorithm='GANNS-NSW',
        dataset=args.dataset, metric='cosine_normalized_l2',
        base_shape=list(x.shape), query_shape=list(q.shape),
        base_sha256=meta['base_sha256'], query_sha256=meta['query_sha256'],
        gt_ids_sha256=fingerprint(np.ascontiguousarray(gt)), ground_truth=meta,
        build_params=dict(graph_type='nsw', d_min=16, d_max=32, M_build=64,
                          local_graph_size=2000),
        search_params=dict(M_values=list(M_VALUES), e_values=list(E_VALUES),
                           valid_pairs=[dict(M=M, e=e) for M, e in PARAMS]),
        timing=dict(
            build='three fresh resident GPU graph builds to searchable state; excludes initial H2D, file IO, GT, JIT',
            query='GPU resident normalized queries + SearchK launch + synchronization; excludes initial H2D, result D2H, GT, JIT',
            warmup=2, groups=3, repeats_per_group=3),
        environment=dict(cuda_visible_devices=args.gpu, pid=os.getpid(),
                         module_loading=os.environ.get('CUDA_MODULE_LOADING'),
                         gpu=subprocess.check_output(['nvidia-smi', '--query-gpu=index,name,uuid,driver_version', '--format=csv'], text=True)),
        build_metadata=json.loads((CACHE / f'build_{x.shape[1]}' / 'BUILD.json').read_text()),
        source_sha256={str(f.relative_to(ROOT)): hashlib.sha256(f.read_bytes()).hexdigest()
                       for f in [Path(__file__), Path(__file__).with_name('resident.py'), Path(__file__).with_name('resident.cu'), Path(__file__).with_name('benchmark.py')]},
        binary_sha256=hashlib.sha256((CACHE / f'build_{x.shape[1]}' / 'resident.so').read_bytes()).hexdigest(),
        started=datetime.now(timezone.utc).isoformat(), builds=[], measurements=[], failures=[])
    write_json(out, report)
    backend = GannsNSW(x, q)
    graph = None
    try:
        for repeat in range(3):
            backend.sync(); start = time.perf_counter()
            backend.build(); backend.sync()
            seconds = time.perf_counter() - start
            graph = backend.graph()  # audit and persistence outside build timer
            assert not ((graph < 0) | (graph > len(x))).any(), 'Invalid graph ID'
            report['builds'].append(dict(repeat=repeat, seconds=seconds,
                                        graph_sha256=fingerprint(graph), graph_bytes=graph.nbytes,
                                        sentinel_edges=int((graph == len(x)).sum())))
            write_json(out, report)
            print(args.dataset, 'build', repeat, seconds, flush=True)
            if repeat < 2:
                backend.release_graph()
        report['build_mean_s'] = statistics.mean(b['seconds'] for b in report['builds'])
        report['build_sd_s'] = statistics.stdev(b['seconds'] for b in report['builds'])
        graph_dir = OUT / 'index'; graph_dir.mkdir(exist_ok=True)
        graph_path = graph_dir / f'{args.dataset}.nsw'
        write_graph(graph_path, graph)
        report['index'] = dict(path=str(graph_path.relative_to(ROOT)), sha256=hashlib.sha256(graph_path.read_bytes()).hexdigest(),
                              n=int(graph.shape[0]), degree=int(graph.shape[1]))
        report['query_build_repeat'] = 2
        for batch in (1000, 10000):
            for M, e in PARAMS:
                _, groups = measure(lambda: backend.search(batch, M, e), backend.sync)
                ids = backend.download(batch)
                result = recall(ids, gt[:batch], len(x))
                if not result['valid']:
                    raise RuntimeError(dict(batch=batch, M=M, e=e, result=result))
                row = dict(batch_size=batch, params=dict(M=M, e=e), pipeline_group_seconds=groups,
                           qps=batch / statistics.mean(groups), **result)
                report['measurements'].append(row)
                write_json(out, report)
                print(args.dataset, batch, M, e, f'recall={row["recall_at_10"]:.6f}', f'qps={row["qps"]:.0f}', flush=True)
        report['status'] = 'complete'; report['finished'] = datetime.now(timezone.utc).isoformat()
        write_json(out, report)
    except BaseException as exc:
        report['status'] = 'failed'; report['error'] = repr(exc); write_json(out, report); raise
    finally:
        backend.close()


if __name__ == '__main__':
    main()
