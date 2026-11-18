"""One fresh build per process; validity checks always outside build timing."""
import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
import numpy as np
from .common import ROOT, RUN, CACHE, METHODS, DATASETS, dump, digest, affinity


def valid(ids, distances, n):
    ids, distances = np.asarray(ids), np.asarray(distances)
    assert ids.shape == distances.shape == (16, 10)
    assert np.all((ids >= 0) & (ids < n)) and np.isfinite(distances).all()
    assert all(len(set(row.tolist())) == 10 for row in ids)
    return dict(validity_passed=True, validity_queries=16,
        neighbors_sha256=__import__('hashlib').sha256(ids.tobytes()).hexdigest())


def gpu_build(method, x, q, smoke, folder):
    import cupy as cp
    from cuvs.common import Resources
    from cuvs.neighbors import ivf_flat, ivf_pq
    module = ivf_flat if method == 'ivf_flat' else ivf_pq
    nc = 32 if smoke else 2000
    params = dict(n_lists=nc, metric='inner_product', add_data_on_build=True,
        kmeans_n_iters=(3 if smoke else (300 if method == 'ivf_flat' else 20)),
        kmeans_trainset_fraction=1.0 if method == 'ivf_flat' else 0.5)
    if method == 'ivf_pq':
        params.update(pq_bits=8, pq_dim={128:128, 200:256, 512:512}[x.shape[1]],
                      codebook_kind='subspace', force_random_rotation=False)
    p = module.IndexParams(**params)
    resources = Resources()
    cp.cuda.runtime.free(0); cp.cuda.runtime.deviceSynchronize()
    start = time.perf_counter()
    device = cp.asarray(x)
    cp.cuda.runtime.deviceSynchronize()
    h2d_s = time.perf_counter()-start
    build_start = time.perf_counter()
    index = module.build(p, device, resources=resources)
    resources.sync(); cp.cuda.runtime.deviceSynchronize()
    build_s = time.perf_counter()-build_start
    total_s = time.perf_counter()-start
    assert index.trained and index.n_lists == nc and index.dim == x.shape[1]
    if method == 'ivf_pq':
        rows = len(index)
    else:
        # This installed Flat Python API exposes no row count. Read its serialized
        # header outside timing instead of assuming the input cardinality.
        snapshot = folder/'flat_audit.index'
        module.save(str(snapshot), index, resources=resources)
        with snapshot.open('rb') as f:
            dtype_header = f.read(4)
            assert dtype_header.startswith(b'<f4'), dtype_header
            version = int(np.load(f, allow_pickle=False))
            rows = int(np.load(f, allow_pickle=False))
            saved_dim = int(np.load(f, allow_pickle=False))
        assert version >= 1 and saved_dim == x.shape[1]
        snapshot.unlink()
    assert rows == len(x)
    query = cp.asarray(q); cp.cuda.runtime.deviceSynchronize()
    dist, ids = module.search(module.SearchParams(n_probes=16), index, query, 10, resources=resources)
    resources.sync(); cp.cuda.runtime.deviceSynchronize()
    audit = valid(cp.asnumpy(ids), cp.asnumpy(dist), len(x))
    return dict(native_build_s=build_s, host_to_ready_s=total_s, input_allocation_h2d_s=h2d_s,
                input_location='GPU', index_rows=rows, params=params, **audit)


def scann_build(x, q, smoke):
    import scann
    params = dict(num_leaves=32 if smoke else 2000, training_sample_size=len(x),
        tree_iterations=3 if smoke else 12, ah_iterations=3 if smoke else 10,
        dimensions_per_block=2, anisotropic_quantization_threshold=.2, reorder=500,
        ah_training_sample_size=min(100000,len(x)), training_threads=8)
    builder = (scann.scann_ops_pybind.builder(x, 10, 'dot_product')
        .tree(num_leaves=params['num_leaves'], num_leaves_to_search=16,
              training_sample_size=len(x), training_iterations=params['tree_iterations'])
        .score_ah(2, anisotropic_quantization_threshold=.2,
                  training_sample_size=params['ah_training_sample_size'], training_iterations=params['ah_iterations'])
        .reorder(500).set_n_training_threads(8))
    config = builder.create_config()
    start = time.perf_counter()
    index = builder.build()
    seconds = time.perf_counter()-start
    assert index.size() == len(x)
    ids, scores = index.search_batched(q, final_num_neighbors=10)
    # Serialized dataset/partitions are not written inside build timing.
    return dict(native_build_s=seconds, host_to_ready_s=seconds, input_allocation_h2d_s=0,
                input_location='CPU', index_rows=index.size(), params=params, scann_config=config,
                **valid(ids, scores, len(x)))


def semhash_build(x, q):
    from semhash import SemHash
    from baseline.dedup_extensions.semhash_adapter import PrecomputedEncoder
    encoder = PrecomputedEncoder()
    start = time.perf_counter()
    records = [f'S:{i}' for i in range(len(x))]
    record_s = time.perf_counter()-start
    native_start = time.perf_counter()
    instance = SemHash.from_embeddings(x, records, encoder, ann_backend='usearch',
        connectivity=16, expansion_add=128, expansion_search=64)
    native_s = time.perf_counter()-native_start
    total_s = time.perf_counter()-start
    index = instance.index.backend.index
    assert len(index) == len(x) and index.connectivity == 16 and index.expansion_add == 128
    matches = index.search(q, count=10, threads=8)
    return dict(native_build_s=native_s, host_to_ready_s=total_s, record_preparation_s=record_s,
        input_allocation_h2d_s=0, input_location='CPU', index_rows=len(index),
        params=dict(connectivity=16, expansion_add=128, index_dtype=str(index.dtype)),
        **valid(matches.keys, matches.distances, len(x)))


def nemo_build(x, q, smoke, folder):
    import cupy as cp
    import cudf
    import torch
    import ray
    import pyarrow.parquet as pq
    from cuml.cluster import KMeans
    from cuml.internals.input_utils import input_to_cuml_array
    from nemo_curator.pipeline import Pipeline
    from nemo_curator.backends.ray_actor_pool import RayActorPoolExecutor
    from nemo_curator.stages.deduplication.semantic.kmeans import KMeansStage
    from nemo_curator.stages.deduplication.semantic.ranking import RankingStrategy
    from baseline.incremental_dedup.nemo_native import init_ray, write_embeddings
    from baseline.incremental_dedup.common import precision
    precision()
    nc, iterations = (32, 3) if smoke else (2000, 300)
    start = time.perf_counter()
    client = init_ray(str(folder)+str(time.time_ns()))
    startup_s = time.perf_counter()-start
    try:
        torch.cuda.synchronize()
        start = time.perf_counter()
        write_embeddings(folder/'history', x, np.arange(len(x), dtype='i8'), 0)
        serialization_s = time.perf_counter()-start
        params = dict(n_clusters=nc, max_iter=iterations, tol=1e-4, random_state=100,
                      init='k-means||', n_init=1, fit_data_fraction=None)
        pipeline = Pipeline(name='index_build_comparison')
        pipeline.add_stage(KMeansStage(**params, id_field='id', embedding_field='embeddings',
            input_path=str(folder/'history'), output_path=str(folder/'partitioned'),
            cache_path=str(folder/'centers'), metadata_fields=['source'], embedding_dim=x.shape[1], verbose=False))
        native_start = time.perf_counter()
        pipeline.run(RayActorPoolExecutor())
        torch.cuda.synchronize()
        native_s = time.perf_counter()-native_start
        layout_start = time.perf_counter()
        centers = np.load(folder/'centers/kmeans_centroids.npy').astype('f4', copy=False)
        labels = np.full(len(x), -1, dtype='i4')
        all_ids = []
        for file in (folder/'partitioned').rglob('*.parquet'):
            ids = pq.ParquetFile(file).read(columns=['id']).column('id').to_numpy().astype('i8')
            c = int(next(p.split('=')[1] for p in file.parts if p.startswith('centroid=')))
            labels[ids] = c
            all_ids.append(ids)
        rank = RankingStrategy.metadata_based(['source','id'], ascending=[True,True])
        ordered = rank.rank_cluster(cudf.DataFrame({'source':np.zeros(len(x),dtype='i4'),
                              'id':np.arange(len(x),dtype='i8')}))['id'].to_numpy()
        partitions = [(ordered[labels[ordered] == c], x[ordered[labels[ordered] == c]].copy()) for c in range(nc)]
        router = KMeans(n_clusters=nc, output_type='cupy', random_state=100, n_init=1)
        router.cluster_centers_ = input_to_cuml_array(cp.asarray(centers), order='C').array
        router.n_features_in_ = x.shape[1]
        torch.cuda.synchronize()
        layout_s = time.perf_counter()-layout_start
        total_s = time.perf_counter()-start
        # Integrity checks/serialization outside build. No full pairwise dedup.
        assert centers.shape == (nc, x.shape[1]) and np.isfinite(centers).all()
        assert np.array_equal(np.sort(np.concatenate(all_ids)), np.arange(len(x)))
        assert sum(len(ids) for ids, _ in partitions) == len(x)
        tensor = torch.Tensor(cp.asarray(q, dtype=cp.float32))
        tensor = tensor / torch.norm(tensor, dim=1, keepdim=True)
        query_labels = cp.asnumpy(router.predict(cp.asarray(tensor)))
        assert np.all((query_labels >= 0) & (query_labels < nc))
        np.savez(folder/'partition_metadata.npz', centers=centers, labels=labels)
        result = dict(native_build_s=native_s, host_to_ready_s=total_s,
            runtime_start_s=startup_s, cold_host_to_ready_s=startup_s+total_s,
            history_serialization_s=serialization_s, static_layout_router_s=layout_s,
            input_allocation_h2d_s=None, input_location='CPU/internal Parquet workflow',
            scope='deduplication clustering and partition preparation, no pairwise',
            native_scope='official pipeline.run, including actor creation/cleanup and internal ray.shutdown',
            params=params, validity_passed=True, index_rows=len(x), partition_count=nc,
            transfer_note='Internal CPU/GPU transfer included in workflow; not separately estimated')
        return result
    finally:
        ray.shutdown(); client.stop()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--method', choices=METHODS, required=True)
    p.add_argument('--dataset', choices=DATASETS, required=True)
    p.add_argument('--rep', type=int, default=0)
    p.add_argument('--smoke', action='store_true')
    a = p.parse_args()
    cpus = affinity()
    name = f'{a.dataset}_{a.method}_'+('smoke' if a.smoke else f'rep{a.rep}')
    folder = CACHE/'jobs'/name; folder.mkdir(parents=True, exist_ok=False)
    output = RUN/'jobs'/f'{name}.json'
    assert not output.exists()
    result = dict(status='running', method=a.method, dataset=a.dataset, smoke=a.smoke,
        repeat=a.rep, pid=os.getpid(), started_unix=time.time(), python=sys.executable,
        cpus=cpus, cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
        versions={d.metadata['Name']:d.version for d in importlib.metadata.distributions()
                  if d.metadata['Name'].lower().replace('_','-') in
                  {'cuvs-cu12','scann','nemo-curator','cuml-cu12','semhash','usearch','cupy-cuda12x'}})
    dump(output, result)
    try:
        if a.smoke:
            rng = np.random.default_rng(100)
            d = {'SIFT':128, 'T2I':200, 'LAION':512}[a.dataset]
            x = rng.normal(size=(4096, d)).astype('f4')
            x /= np.linalg.norm(x, axis=1, keepdims=True)
            q = x[:16].copy()
            file = folder/'base.fbin'
            with file.open('xb') as f:
                np.asarray(x.shape, dtype='<i4').tofile(f); x.tofile(f)
        else:
            meta = json.loads((RUN/'DATA.json').read_text())[a.dataset]
            file = Path(meta['base_path'])
            assert digest(file) == meta['file_sha256']
            x = np.array(np.memmap(file, mode='r', dtype='<f4', offset=8, shape=tuple(meta['shape'])), copy=True)
            q = np.load(meta['query_path'], allow_pickle=False)
            result['data'] = meta
        if a.method in ['ivf_flat', 'ivf_pq']:
            value = gpu_build(a.method, x, q, a.smoke, folder)
        elif a.method == 'scann':
            value = scann_build(x, q, a.smoke)
        elif a.method == 'semhash':
            value = semhash_build(x, q)
        elif a.method == 'nemo':
            value = nemo_build(x, q, a.smoke, folder)
        else:
            exe = CACHE/'rabitq_build'
            subprocess.run([str(exe), str(file), str(folder/'native.json'),
                            '32' if a.smoke else '2000', '3' if a.smoke else '20'], check=True)
            value = json.loads((folder/'native.json').read_text())
            value['params'] = dict(n_lists=32 if a.smoke else 2000, bits_per_dim=8,
                kmeans_n_iters=3 if a.smoke else 20, max_train_points_per_cluster=256, fast_quantize_flag=True)
            value['binary_sha256'] = digest(exe)
        result.update(value, status='complete', finished_unix=time.time())
        dump(output, result)
        # Only remove this successful job's own bulky intermediates, outside timing.
        for part in ['history','partitioned']:
            path = folder/part
            if path.exists() and not path.is_symlink():
                shutil.rmtree(path)
        print(json.dumps(result, ensure_ascii=False), flush=True)
    except BaseException:
        result.update(status='failed', traceback=traceback.format_exc(), finished_unix=time.time())
        dump(output, result)
        raise


if __name__ == '__main__':
    main()
