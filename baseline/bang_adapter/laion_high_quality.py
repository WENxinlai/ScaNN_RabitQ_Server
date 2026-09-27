"""Build and scan one persisted LAION BANG index at a selected PQ quality.

The graph/PQ index is built once, copied to V100/anns_bang_high_quality/, and
all L values are then scanned on that same index. Query timing follows the
formal BANG protocol; compilation and input preparation are excluded.
"""
import argparse
import hashlib
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from setup import ROOT, CACHE, MKL
from resident import Bang, compile_resident
from check import write_bin, convert_graph, read_bin
sys.path.insert(0, str(ROOT / 'baseline'))
from benchmark_anns_confirmed import measure, recall
from benchmark import dataset, LENGTHS

OUT = ROOT / 'V100' / 'anns_bang_high_quality'


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--chunks', type=int, choices=(100, 256), required=True,
                    help='PQ bytes/chunks per vector')
    ap.add_argument('--l-build', type=int, default=200)
    ap.add_argument('--graph-degree', type=int, default=64)
    ap.add_argument('--capacity-floor', type=int, default=512)
    ap.add_argument('--work-root', type=Path, default=Path('/dev/shm'))
    args = ap.parse_args()
    if args.capacity_floor < 512:
        raise ValueError('capacity floor must be >=512 for complete scan')
    name = f'LAION_pq{args.chunks}_Lbuild{args.l_build}_R{args.graph_degree}'
    out = OUT / name
    if out.exists():
        raise FileExistsError(f'output already exists: {out}')
    out.mkdir(parents=True)
    work = args.work_root / f'bang_{name}'
    if work.exists():
        raise FileExistsError(f'work directory already exists: {work}')
    work.mkdir(parents=True)
    x, q, gt, meta = dataset('LAION')
    n, d = x.shape
    assert n == 1_000_000 and d == 512 and len(q) == 10_000
    libs = {L: compile_resident(d, args.chunks, L, capacity_floor=args.capacity_floor)
            for L in LENGTHS}
    index_out = out / 'index'
    index_out.mkdir()
    base = work / 'base.bin'
    prefix = work / 'index'
    graph = work / 'graph.bin'
    write_bin(base, x)
    b_gb = n * (args.chunks + 0.5) / 1024**3
    command = [str(CACHE / 'diskann_build/tests/build_disk_index'), 'float', 'l2',
               str(base), str(prefix), str(args.graph_degree), str(args.l_build),
               str(b_gb), '8', '16', '0']
    env = dict(os.environ, OMP_NUM_THREADS='16', MKL_NUM_THREADS='16',
               LD_LIBRARY_PATH=str(MKL / 'lib') + ':' + os.environ.get('LD_LIBRARY_PATH', ''))
    report = dict(
        status='running', algorithm='BANG-InMemory', dataset='LAION',
        configuration=dict(pq_chunks=args.chunks, graph_degree=args.graph_degree,
                          l_build=args.l_build, capacity_floor=args.capacity_floor,
                          cpu_threads=16, build_memory_gb=b_gb),
        base_shape=list(x.shape), query_shape=list(q.shape),
        base_sha256=meta['base_sha256'], query_sha256=meta['query_sha256'],
        ground_truth=meta, gt_ids_sha256=sha(ROOT / '.cache/anns_confirmed/LAION/run_20260914_final/gt.npy')
            if (ROOT / '.cache/anns_confirmed/LAION/run_20260914_final/gt.npy').exists() else None,
        timing=dict(
            build='DiskANN graph/PQ + intermediate IO + graph conversion + GPU resident workspace preparation',
            build_excludes='input preparation, GT, CUDA JIT, initial query transfer',
            query='resident reset + PQ lookup + graph traversal/control sync + exact rerank/top10 + final sync',
            query_excludes='index/query upload, result download, build, GT, CUDA JIT',
            warmup=2, groups=3, repeats_per_group=3),
        environment=dict(cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
                         gpu=subprocess.check_output(['nvidia-smi', '--query-gpu=index,name,uuid,memory.used', '--format=csv'], text=True),
                         started=datetime.now(timezone.utc).isoformat()),
        source_sha256={str(p.relative_to(ROOT)): sha(p) for p in
                       [Path(__file__), Path(__file__).with_name('resident.py'), Path(__file__).with_name('resident.cu'), Path(__file__).with_name('benchmark.py')]},
        build_command=command, builds=[], measurements=[], failures=[])
    (out / 'RESULT.json').write_text(json.dumps(report, indent=2) + '\n')
    try:
        start = time.perf_counter()
        with (out / 'build.log').open('w') as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=env, check=True)
        after_native = time.perf_counter()
        codes = read_bin(str(prefix) + '_pq_compressed.bin', 'u1')
        if codes.shape != (n, args.chunks):
            raise RuntimeError(f'PQ chunk mismatch: requested {args.chunks}, built {codes.shape}')
        metadata = convert_graph(str(prefix) + '_disk.index', graph, x)
        after_conversion = time.perf_counter()
        report['actual_pq_chunks'] = int(codes.shape[1])
        prepare = Bang(graph, prefix, q, metadata['medoid'], 512,
                       library=libs[512], defer_query=True)
        prepare.sync()
        prepare.close()
        after_prepare = time.perf_counter()
        report['build'] = dict(total_s=after_prepare - start,
                               native_cpu_io_s=after_native - start,
                               conversion_s=after_conversion - after_native,
                               gpu_prepare_s=after_prepare - after_conversion,
                               graph_metadata=metadata,
                               graph_sha256=sha(graph),
                               pq_sha256=sha(str(prefix) + '_pq_compressed.bin'),
                               pivots_sha256=sha(str(prefix) + '_pq_pivots.bin'))
        # Persist only the files needed by the resident adapter.
        files = [graph, Path(str(prefix) + '_pq_compressed.bin'),
                 Path(str(prefix) + '_pq_pivots.bin'),
                 Path(str(prefix) + '_pq_pivots.bin_centroid.bin'),
                 Path(str(prefix) + '_pq_pivots.bin_chunk_offsets.bin'),
                 Path(str(prefix) + '_pq_pivots.bin_rearrangement_perm.bin')]
        for src in files:
            shutil.copy2(src, index_out / src.name)
        (index_out / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
        report['index'] = dict(path=str(index_out.relative_to(ROOT)), files={p.name: sha(p) for p in index_out.iterdir() if p.is_file()})
        report['build']['index_files_persisted'] = True
        (out / 'RESULT.json').write_text(json.dumps(report, indent=2) + '\n')
        # Scan all budgets on this single persisted graph/PQ index.
        for batch in (1000, 10000):
            for L in LENGTHS:
                idx = None
                try:
                    idx = Bang(graph, prefix, q[:batch], metadata['medoid'], L,
                               library=libs[L])
                    _, groups = measure(idx.search, idx.sync)
                    ids = idx.download()
                    result = recall(ids, gt[:batch], n)
                    if not result['valid']:
                        raise RuntimeError(str(result))
                    row = dict(batch_size=batch, params=dict(L=L), parent_capacity=max(args.capacity_floor, L + 120, 2 * L),
                               pipeline_group_seconds=groups,
                               qps=batch / statistics.mean(groups), **result)
                    report['measurements'].append(row)
                    print(batch, L, result['recall_at_10'], row['qps'], flush=True)
                except Exception as exc:
                    report['failures'].append(dict(batch_size=batch, L=L, error=str(exc)))
                    print(batch, L, 'FAILED', exc, flush=True)
                finally:
                    if idx is not None:
                        idx.close()
                (out / 'RESULT.json').write_text(json.dumps(report, indent=2) + '\n')
        report['status'] = 'complete' if not report['failures'] else 'partial'
        report['finished'] = datetime.now(timezone.utc).isoformat()
        (out / 'RESULT.json').write_text(json.dumps(report, indent=2) + '\n')
        manifest = dict(status=report['status'], result='RESULT.json', index=report.get('index'), build=report.get('build'),
                        measurements=len(report['measurements']), failures=report['failures'])
        (out / 'INDEX_MANIFEST.json').write_text(json.dumps(manifest, indent=2) + '\n')
    except BaseException as exc:
        report['status'] = 'failed'; report['error'] = repr(exc)
        (out / 'RESULT.json').write_text(json.dumps(report, indent=2) + '\n')
        raise
    finally:
        if report.get('status') in ('complete', 'partial') and work.exists():
            shutil.rmtree(work)


if __name__ == '__main__':
    main()
