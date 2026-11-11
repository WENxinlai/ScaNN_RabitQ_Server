"""Explicit cached-partition SemDeDup and lower-connectivity SemHash variants."""
import logging
from pathlib import Path
import time
from types import SimpleNamespace
import numpy as np

from baseline.incremental_dedup.common import precision, sha_array
from baseline.dedup_extensions.semhash_adapter import PrecomputedEncoder, SemHashRunner
from baseline.dedup_extensions.semdedup_adapter import load_modules


class DegreeSemHashRunner(SemHashRunner):
    def __init__(self, base, connectivity):
        from semhash import SemHash
        self.encoder = PrecomputedEncoder()
        start = time.perf_counter()
        self.instance = SemHash.from_embeddings(base, [f'S:{i}' for i in range(len(base))],
            self.encoder, ann_backend='usearch', connectivity=connectivity,
            expansion_add=128, expansion_search=64)
        index = self.instance.index.backend.index
        assert index.connectivity == connectivity and index.expansion_add == 128
        assert len(index) == len(base) and self.instance.index.vectors.dtype == np.float32
        self.preparation = dict(build_s=time.perf_counter()-start,
            connectivity=int(index.connectivity), expansion_add=int(index.expansion_add),
            index_dtype=str(index.dtype), index_memory_bytes=int(index.memory_usage),
            original_vectors_location='CPU FP32', original_vectors_bytes=int(base.nbytes),
            first_candidates=100, dense_candidates=1000)


class CachedSemDeDupRunner:
    """Train only S once; reuse CPU partitions and GPU centroid routing index.

    For each touched cluster retain the original dense S+Q pairwise kernel and
    Q-origin mask. S-only clusters have no Q outputs, so need no per-batch work.
    No custom cross-only GEMM or top-k search replaces the official comparison.
    """
    def __init__(self, base, clusters, folder, iterations=100):
        import torch
        precision()
        cluster, sorter, self.dedup = load_modules()
        self.base = base
        self.clusters = clusters
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=False)
        logger = logging.getLogger('semdedup_reuse')
        logger.addHandler(logging.NullHandler())
        torch.cuda.synchronize()
        start = time.perf_counter()
        self.kmeans = cluster.compute_centroids(base, ncentroids=clusters, niter=iterations,
            seed=1234, Kmeans_with_cos_dist=True, save_folder=str(self.folder/'clusters'),
            logger=logger, verbose=False)
        torch.cuda.synchronize()
        cluster_s = time.perf_counter()-start
        start = time.perf_counter()
        sorter.assign_and_sort_clusters(base, np.array([f'row:{i}' for i in range(len(base))]),
            sim_metric='cosine', keep_hard=True, kmeans_with_cos_dist=True,
            save_folder=str(self.folder/'clusters'), sorted_clusters_file_loc=str(self.folder/'sorted'),
            cluster_ids=range(clusters), logger=logger)
        self.labels = np.load(self.folder/'clusters/nearest_cent.npy')
        self.centers = np.load(self.folder/'clusters/kmeans_centroids.npy')
        self.partitions = []
        seen = []
        for c in range(clusters):
            rows = np.load(self.folder/f'sorted/cluster_{c}.npy')
            if len(rows):
                ids = rows[:, 1].astype('i8')
                rows = rows[np.argsort(ids, kind='stable')]
                ids = rows[:, 1].astype('i8')
            else:
                ids = np.empty(0, dtype='i8')
                rows = np.empty((0, 4), dtype='<U32')
            assert np.all(self.labels[ids] == c)
            seen.append(ids)
            self.partitions.append((rows, base[ids].copy()))
        assert np.array_equal(np.sort(np.concatenate(seen)), np.arange(len(base)))
        self.job = self.dedup.SemDeDupJob(SimpleNamespace(seed=1234), 0)
        torch.cuda.synchronize()
        layout_s = time.perf_counter()-start
        self.fingerprint = self.snapshot()
        self.preparation = dict(clustering_s=cluster_s, static_partition_s=layout_s,
            build_s=cluster_s+layout_s, clusters=clusters, spherical=True, iterations=iterations,
            seed=1234, training_rows_upper_bound=min(len(base),clusters*int(self.kmeans.cp.max_points_per_centroid)),
            original_vectors_bytes=int(base.nbytes), partition_vectors_bytes=int(base.nbytes),
            partition_metadata_bytes=sum(rows.nbytes for rows,_ in self.partitions),
            original_vectors_location='CPU FP32 original + partition copies; touched S/Q upload inside batch',
            centroid_location='GPU Faiss index; CPU FP32 audit copy',
            centroid_bytes=int(self.centers.nbytes), fingerprint=self.fingerprint)

    def snapshot(self):
        return dict(labels=sha_array(self.labels), centers=sha_array(self.centers),
                    vectors=[sha_array(x) for _,x in self.partitions],
                    rows=[sha_array(r) for r,_ in self.partitions])

    def query(self, query, tau):
        import torch
        torch.cuda.synchronize()
        start = time.perf_counter()
        _, labels = self.kmeans.index.search(query, 1)
        labels = labels.reshape(-1)
        scores = np.full(len(query), -np.inf, dtype='f4')
        touched = np.unique(labels)
        matrix_pairs = 0
        for c in touched:
            qi = np.flatnonzero(labels == c)
            historical_rows, historical_vectors = self.partitions[c]
            h = len(historical_vectors)
            # Assemble source/id ascending metadata as expected by native kernel.
            qrows = np.array([[f'row:{len(self.base)+i}', str(len(self.base)+i), '0', str(c)] for i in qi])
            rows = np.concatenate([historical_rows, qrows])
            vectors = np.concatenate([historical_vectors, query[qi]])
            self.job.args.history_count = h
            result = self.job.semdedup(rows, torch.from_numpy(vectors), 'cuda').numpy()
            scores[qi] = result[h:]
            matrix_pairs += len(vectors)**2
        flags = np.asarray(scores >= tau, dtype=bool)
        torch.cuda.synchronize()
        elapsed = time.perf_counter()-start
        return flags, elapsed, dict(scores=scores, labels=labels,
            touched_clusters=len(touched), dense_matrix_entries=matrix_pairs)

    def audit(self, query, flags, diag, tau):
        # CPU FP64, diagnostic only, outside timed calls; all candidate S rows.
        best = np.full(len(query), -np.inf)
        for c in np.unique(diag['labels']):
            ids = np.flatnonzero(diag['labels'] == c)
            vectors = self.partitions[c][1]
            if not len(vectors):
                continue
            for lo in range(0, len(ids), 64):
                batch = ids[lo:lo+64]
                best[batch] = (query[batch].astype('f8') @ vectors.astype('f8').T).max(1)
        assert np.array_equal(flags, best >= tau), 'FP64 same-partition decisions differ'
        return dict(all_same_partition_decisions_match_fp64=True,
                    max_score_error=float(np.max(np.abs(best[np.isfinite(best)]-diag['scores'][np.isfinite(best)]))))
