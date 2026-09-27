"""Build and scan one persisted SIFT BANG index for a complete 0.85--0.99 curve."""
import hashlib
import json
import os
import shutil
import statistics
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

from setup import ROOT, CACHE, MKL
from resident import Bang, compile_resident
from check import write_bin, convert_graph, read_bin
from rerun_capacity import dataset
import sys
sys.path.insert(0, str(ROOT / 'baseline'))
from benchmark_anns_confirmed import measure, recall

LENGTHS = (8, 12, 16, 24, 32, 48, 64, 80, 96, 128, 160, 192, 224, 256, 320, 384, 448, 512)
OUT = ROOT / 'V100' / 'anns_bang_complete'
NAME = 'SIFT_pq100_Lbuild200_R64'


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def main():
    out = OUT / NAME
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    work = Path('/dev/shm') / ('bang_' + NAME)
    if work.exists():
        raise FileExistsError(work)
    work.mkdir(parents=True)
    x, q, gt, meta = dataset('SIFT')
    n, dim = x.shape
    assert (n, dim, len(q)) == (1_000_000, 128, 10_000)
    libs = {L: compile_resident(dim, 100, L, capacity_floor=512) for L in LENGTHS}
    base = work / 'base.bin'
    prefix = work / 'index'
    graph = work / 'graph.bin'
    write_bin(base, x)
    command = [str(CACHE / 'diskann_build/tests/build_disk_index'), 'float', 'l2',
               str(base), str(prefix), '64', '200', str(n * 100.5 / 1024**3), '8', '16', '0']
    env = dict(os.environ, OMP_NUM_THREADS='16', MKL_NUM_THREADS='16',
               LD_LIBRARY_PATH=str(MKL / 'lib') + ':' + os.environ.get('LD_LIBRARY_PATH', ''))
    report = dict(
        status='running', algorithm='BANG-InMemory', dataset='SIFT',
        configuration=dict(R=64, L_build=200, pq_chunks=100, capacity='max(512,L+120,2L)',
                          cpu_threads=16, lengths=list(LENGTHS)),
        base_shape=list(x.shape), query_shape=list(q.shape),
        base_sha256=meta['base_sha256'], query_sha256=meta['query_sha256'],
        ground_truth=meta,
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
                       [Path(__file__), Path(__file__).with_name('resident.py'),
                        Path(__file__).with_name('resident.cu'), Path(__file__).with_name('benchmark.py')]},
        build_command=command, builds=[], measurements=[], failures=[])
    (out / 'RESULT.json').write_text(json.dumps(report, indent=2) + '\n')
    try:
        start = time.perf_counter()
        with (out / 'build.log').open('w') as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=env, check=True)
        after_native = time.perf_counter()
        metadata = convert_graph(str(prefix) + '_disk.index', graph, x)
        after_conversion = time.perf_counter()
        prepare = Bang(graph, prefix, q, metadata['medoid'], 512,
                       library=libs[512], defer_query=True)
        prepare.sync(); prepare.close()
        after_prepare = time.perf_counter()
        codes_path = Path(str(prefix) + '_pq_compressed.bin')
        codes_shape = list(read_bin(str(codes_path), 'u1').shape)
        assert codes_shape == [n, 100], codes_shape
        report['actual_pq_chunks'] = codes_shape[1]
        report['build'] = dict(total_s=after_prepare - start,
                               native_cpu_io_s=after_native - start,
                               conversion_s=after_conversion - after_native,
                               gpu_prepare_s=after_prepare - after_conversion,
                               graph_metadata=metadata,
                               graph_sha256=sha(graph),
                               pq_sha256=sha(codes_path),
                               pivots_sha256=sha(str(prefix) + '_pq_pivots.bin'))
        index_out = out / 'index'
        index_out.mkdir()
        files = [graph, codes_path, Path(str(prefix) + '_pq_pivots.bin'),
                 Path(str(prefix) + '_pq_pivots.bin_centroid.bin'),
                 Path(str(prefix) + '_pq_pivots.bin_chunk_offsets.bin'),
                 Path(str(prefix) + '_pq_pivots.bin_rearrangement_perm.bin')]
        for src in files:
            shutil.copy2(src, index_out / src.name)
        (index_out / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
        report['index'] = dict(path=str(index_out.relative_to(ROOT)),
                               files={p.name: sha(p) for p in index_out.iterdir() if p.is_file()})
        report['build']['index_files_persisted'] = True
        (out / 'RESULT.json').write_text(json.dumps(report, indent=2) + '\n')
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
                    row = dict(batch_size=batch, params=dict(L=L),
                               parent_capacity=max(512, L + 120, 2 * L),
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
        (out / 'INDEX_MANIFEST.json').write_text(json.dumps(dict(
            status=report['status'], result='RESULT.json', index=report.get('index'),
            build=report.get('build'), measurements=len(report['measurements']),
            failures=report['failures']), indent=2) + '\n')
    except BaseException as exc:
        report['status'] = 'failed'; report['error'] = repr(exc)
        (out / 'RESULT.json').write_text(json.dumps(report, indent=2) + '\n')
        raise
    finally:
        if report.get('status') in ('complete', 'partial') and work.exists():
            shutil.rmtree(work)


if __name__ == '__main__':
    main()
