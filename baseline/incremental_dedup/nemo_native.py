"""Official NeMo workflow adapter: input/output only, never cross-only GEMM."""
import argparse
from pathlib import Path
import os
import time
import traceback
import numpy as np
from baseline.incremental_dedup.common import (ROOT, Monitor, normalize, precision, source_manifest,
    write_json, sha_file, metrics)


def write_embeddings(directory, vectors, ids, source):
    import pyarrow as pa
    import pyarrow.parquet as pq
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    for lo in range(0, len(vectors), 65536):
        x = np.ascontiguousarray(vectors[lo:lo + 65536], dtype='f4')
        # Variable List<float32>, matching cuDF's supported input column.
        values = pa.array(x.reshape(-1), type=pa.float32())
        offsets = pa.array(np.arange(len(x) + 1, dtype='i4') * x.shape[1])
        table = pa.table({'id': pa.array(ids[lo:lo + len(x)], type=pa.int64()),
            'source': pa.array(np.full(len(x), source, dtype='i4')),
            'embeddings': pa.ListArray.from_arrays(offsets, values)})
        pq.write_table(table, directory / f'{lo:08d}.parquet', compression='snappy')


def init_ray(run_id):
    import ray
    import sys
    from nemo_curator.core.client import RayClient
    precision()
    # Do not use /tmp: the shared /tmp volume is nearly full.
    import hashlib
    temp = ROOT / '.cache/ir' / hashlib.sha256(run_id.encode()).hexdigest()[:8]
    temp.mkdir(parents=True, exist_ok=False)
    if os.environ.get('RAY_ADDRESS'):
        raise RuntimeError('Refuse to use an unrelated existing Ray cluster')
    os.environ['PATH'] = str(Path(sys.executable).parent) + os.pathsep + os.environ['PATH']
    os.environ['RAY_TMPDIR'] = str(temp)
    client = RayClient(num_gpus=1, num_cpus=8, include_dashboard=False,
        ray_temp_dir=str(temp), object_store_memory=1 << 30,
        ray_stdouterr_capture_file=str(temp / 'ray.log'))
    client.start()
    ray.init(address=os.environ['RAY_ADDRESS'], runtime_env={'env_vars': {
        'NVIDIA_TF32_OVERRIDE': '0', 'OMP_NUM_THREADS': '8', 'OPENBLAS_NUM_THREADS': '8'}})
    assert ray.cluster_resources().get('GPU') == 1, ray.cluster_resources()
    assert ray.cluster_resources().get('CPU') == 8, ray.cluster_resources()
    return client


def make_workflow(base_dir, qdir, out, dim, clusters, batch, tau, max_iter=300):
    from nemo_curator.stages.deduplication.semantic.workflow import SemanticDeduplicationWorkflow
    from nemo_curator.stages.deduplication.semantic.ranking import RankingStrategy
    return SemanticDeduplicationWorkflow(
        input_path=[str(base_dir), str(qdir)], output_path=str(out), n_clusters=clusters,
        id_field='id', embedding_field='embeddings', embedding_dim=dim,
        metadata_fields=['source'], max_iter=max_iter, tol=1e-4, random_state=100,
        init='k-means||', n_init=1, fit_data_fraction=None,
        ranking_strategy=RankingStrategy.metadata_based(['source', 'id'], ascending=[True, True]),
        pairwise_batch_size=batch, eps=1. - tau, clear_output=True, verbose=False)


def read_deleted(out, query_ids):
    import pandas as pd
    paths = sorted((Path(out) / 'duplicates').rglob('*.parquet'))
    if not paths:
        raise RuntimeError('Missing duplicate output, not equivalent to all-keep')
    deleted = np.concatenate([pd.read_parquet(p, columns=['id'])['id'].to_numpy() for p in paths])
    return np.isin(query_ids, deleted), deleted


def execute(base_dir, query, query_ids, folder, clusters, batch, tau, max_iter=300):
    import torch
    from nemo_curator.backends.ray_actor_pool import RayActorPoolExecutor
    folder = Path(folder)
    # End-to-end request timer: host Q -> input serialization -> complete workflow -> host flags.
    torch.cuda.synchronize()
    start = time.perf_counter()
    folder.mkdir(parents=True, exist_ok=False)
    write_embeddings(folder / 'query', query, query_ids, 1)
    wf = make_workflow(base_dir, folder / 'query', folder / 'native', query.shape[1], clusters, batch, tau, max_iter)
    result = wf.run(kmeans_executor=RayActorPoolExecutor(), pairwise_executor=RayActorPoolExecutor())
    flags, deleted = read_deleted(folder / 'native', query_ids)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    return flags, deleted, elapsed, result


def audit_clusters(folder, original, original_ids):
    """Audit official earlier-row pairwise against dense FP64 on small fixtures."""
    import pandas as pd
    grouped = {}
    for p in sorted((Path(folder) / 'kmeans_results').rglob('*.parquet')):
        df = pd.read_parquet(p)
        # Hive partition columns are recovered by read_parquet, or the directory name.
        if 'centroid' not in df:
            cluster = next(int(x.split('=')[1]) for x in p.parts if x.startswith('centroid='))
            df['centroid'] = cluster
        for cluster, part in df.groupby('centroid', observed=True):
            grouped.setdefault(int(cluster), []).append(part)
    pairwise = pd.concat([pd.read_parquet(p) for p in (Path(folder) / 'pairwise_results').rglob('*.parquet')])
    pairwise = pairwise.set_index('id')
    position = {int(v): i for i, v in enumerate(original_ids)}
    maximum_error = drift = 0.
    count = 0
    for parts in grouped.values():
        df = pd.concat(parts).sort_values(['source', 'id'])
        x = np.stack(df['embeddings']).astype('f4')
        ids = df['id'].to_numpy()
        assert x.dtype == np.float32
        drift = max(drift, float(np.max(np.abs(x - original[[position[int(v)] for v in ids]]))))
        dots = x.astype('f8') @ x.astype('f8').T
        expected = np.maximum(0, np.triu(dots, k=1).max(axis=0))
        actual = pairwise.loc[ids, 'cosine_sim_score'].to_numpy()
        error = float(np.max(np.abs(actual - expected)))
        maximum_error = max(maximum_error, error)
        assert error < 3e-6, error
        count += len(df)
    assert count == len(original) and len(pairwise) == count
    return dict(rows=count, max_pairwise_fp64_error=maximum_error, max_renormalization_drift=drift)


def smoke(output):
    import ray
    output.mkdir(parents=True, exist_ok=False)
    cache = ROOT / '.cache/semantic_dedup_incremental' / output.parent.name / output.name
    cache.mkdir(parents=True, exist_ok=False)
    r = dict(status='running', kind='native_workflow_rule_validation', source_sha256=source_manifest())
    site = ROOT / '.venvs/nemo_curator/lib/python3.11/site-packages/nemo_curator/stages/deduplication/semantic'
    r['native_source_sha256'] = {n: sha_file(site / (n + '.py')) for n in ['workflow', 'kmeans', 'pairwise', 'ranking', 'identify_duplicates']}
    write_json(output / 'VALIDATION.json', r)
    client = None
    try:
        with Monitor(output / 'GPU.jsonl'):
            client = init_ray(output.parent.name + '_' + output.name)
            # Deliberate historical duplicate: both remain eligible for Q.
            rng = np.random.default_rng(7)
            base = normalize(rng.normal(size=(256, 128)))
            base[1] = base[0]
            query = np.concatenate([base[[0, 3]], normalize(rng.normal(size=(3, 128)))])
            qids = np.arange(len(query), dtype='i8') + len(base)
            write_embeddings(cache / 'history', base, np.arange(len(base), dtype='i8'), 0)
            rows = []
            for clusters in [1, 4]:
                folder = cache / f'k{clusters}'
                pred, deleted, elapsed, _ = execute(cache / 'history', query, qids, folder,
                                                    clusters, 64, .95, max_iter=10)
                expected = (query.astype('f8') @ base.astype('f8').T).max(1) >= .95
                assert np.array_equal(pred, expected), (pred, expected)
                assert 1 in deleted  # Native S deletion is produced but never applied to S.
                audit = audit_clusters(folder / 'native', np.concatenate([base, query]),
                                       np.concatenate([np.arange(len(base)), qids]))
                rows.append(dict(clusters=clusters, metrics=metrics(pred, expected), **audit))
            # Native threshold equality and negative case through full workflow.
            eye = np.eye(128, dtype='f4')
            write_embeddings(cache / 'boundary_history', eye[:2], np.array([0, 1]), 0)
            pred, _, _, _ = execute(cache / 'boundary_history', eye[[0, 2]], np.array([2, 3]),
                cache / 'boundary', 1, 64, 1., max_iter=2)
            assert pred.tolist() == [True, False]
            r.update(status='passed', cases=rows, threshold_equality=True,
                history_untouched=True, pairwise='official module; no replacement', cache=str(cache))
    except BaseException:
        r.update(status='failed', traceback=traceback.format_exc())
        raise
    finally:
        ray.shutdown()
        if client is not None:
            client.stop()
        write_json(output / 'VALIDATION.json', r)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    smoke(args.output)
