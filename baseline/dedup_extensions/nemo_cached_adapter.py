"""Fixed-S adapter: official NeMo KMeansStage and unchanged patched pairwise.

Only orchestration/storage is adapted. Retains the previously audited Q-row
mask in the official kernel; all within-cluster blocks, including S-S, execute.
"""
from pathlib import Path
import shutil
import time
import numpy as np
from baseline.incremental_dedup.common import precision, sha_array, sha_file


class CachedNeMoRunner:
    def __init__(self, base, clusters, folder, iterations=300, batch_size=1024):
        import cupy as cp
        import cudf
        import ray
        import torch
        import pyarrow.parquet as pq
        from cuml.cluster import KMeans
        from cuml.internals.input_utils import input_to_cuml_array
        from nemo_curator.pipeline import Pipeline
        from nemo_curator.backends.ray_actor_pool import RayActorPoolExecutor
        from nemo_curator.stages.deduplication.semantic.kmeans import KMeansStage
        from nemo_curator.stages.deduplication.semantic.ranking import RankingStrategy
        from nemo_curator.stages.deduplication.semantic import pairwise
        from baseline.incremental_dedup.nemo_native import init_ray, write_embeddings
        precision()
        assert 'nemo_overlay' in pairwise.__file__
        self.kernel = pairwise.pairwise_cosine_similarity_batched
        self.base, self.clusters, self.batch_size = base, clusters, batch_size
        folder = Path(folder); folder.mkdir(parents=True, exist_ok=False)
        start = time.perf_counter()
        client = init_ray(str(folder) + str(time.time_ns()))
        ray_s = time.perf_counter()-start
        try:
            start = time.perf_counter()
            write_embeddings(folder/'history', base, np.arange(len(base),dtype='i8'), 0)
            serialization_s = time.perf_counter()-start
            pipeline = Pipeline(name='cached_history_kmeans')
            pipeline.add_stage(KMeansStage(n_clusters=clusters, id_field='id', embedding_field='embeddings',
                input_path=str(folder/'history'), output_path=str(folder/'partitioned'), cache_path=str(folder/'centers'),
                metadata_fields=['source'], embedding_dim=base.shape[1], max_iter=iterations,
                tol=1e-4, random_state=100, init='k-means||', n_init=1, fit_data_fraction=None, verbose=False))
            start = time.perf_counter()
            pipeline.run(RayActorPoolExecutor())
            torch.cuda.synchronize(); clustering_s=time.perf_counter()-start
        finally:
            start = time.perf_counter()
            ray.shutdown(); client.stop()
            shutdown_s=time.perf_counter()-start
        start = time.perf_counter()
        self.centers=np.load(folder/'centers/kmeans_centroids.npy').astype('f4',copy=False)
        assert self.centers.shape==(clusters,base.shape[1])
        self.labels=np.full(len(base),-1,dtype='i4'); seen=np.zeros(len(base),dtype=bool)
        for path in (folder/'partitioned').rglob('*.parquet'):
            frame=pq.ParquetFile(path).read(columns=['id']).to_pandas()
            ids=frame['id'].to_numpy(dtype='i8')
            c=int(next(part.split('=')[1] for part in path.parts if part.startswith('centroid=')))
            assert np.all((ids>=0)&(ids<len(base))) and not seen[ids].any()
            seen[ids]=True; self.labels[ids]=c
        assert seen.all()
        # Official metadata rank once for immutable S; Q IDs are ascending,
        # so appending routed Q preserves source,id ascending for each cluster.
        rank=RankingStrategy.metadata_based(['source','id'],ascending=[True,True])
        ranked=rank.rank_cluster(cudf.DataFrame({'source':np.zeros(len(base),dtype='i4'),'id':np.arange(len(base),dtype='i8')}))
        ordered=ranked['id'].to_numpy(); assert np.array_equal(ordered,np.arange(len(base)))
        self.partitions=[]
        for c in range(clusters):
            ids=ordered[self.labels[ordered]==c]
            self.partitions.append((ids,base[ids].copy()))
        # Rehydrate only fitted attributes; predict uses the original cuML L2
        # centroid assignment routine, with no further fit/update calls.
        self.router=KMeans(n_clusters=clusters,output_type='cupy',max_iter=iterations,random_state=100,n_init=1)
        self.router.cluster_centers_=input_to_cuml_array(cp.asarray(self.centers),order='C').array
        self.router.n_features_in_=base.shape[1]
        self.fingerprint=self.snapshot()
        torch.cuda.synchronize()
        layout_s=time.perf_counter()-start
        start=time.perf_counter()
        np.savez(folder/'partition_metadata.npz',centers=self.centers,labels=self.labels)
        # Reconstruct cached partitions from immutable original S + saved labels.
        # Remove only this build's redundant Parquet intermediates, retaining
        # centers, labels and the original S hash; do not touch historical runs.
        source_hash=sha_array(base)
        for name in ['history','partitioned']:
            path=folder/name
            assert path.parent==folder and not path.is_symlink()
            shutil.rmtree(path)
        persist_s=time.perf_counter()-start
        self.preparation=dict(ray_start_s=ray_s,history_serialization_s=serialization_s,
            official_kmeans_stage_s=clustering_s,ray_shutdown_s=shutdown_s,static_layout_and_router_s=layout_s,
            index_persist_and_cleanup_s=persist_s,
            build_s=ray_s+serialization_s+clustering_s+shutdown_s+layout_s+persist_s,
            clusters=clusters,iterations=iterations,seed=100,clustering_metric='cuML KMeans L2 on internally normalized inputs',
            original_vectors_location='CPU FP32 originals and partitions; touched cluster upload in timed query',
            original_vectors_bytes=int(base.nbytes),partition_vectors_bytes=int(base.nbytes),
            centroid_gpu_bytes=int(self.centers.nbytes),pairwise_batch_size=batch_size,
            kernel_path=pairwise.__file__,kernel_sha256=sha_file(pairwise.__file__),base_sha256=source_hash,
            partition_cache_path=str(folder/'partition_metadata.npz'),
            partition_cache_sha256=sha_file(folder/'partition_metadata.npz'),
            own_parquet_intermediates_removed=True,
            fixed_S=True,full_official_within_cluster_blocks=True)
        # Check rehydrated predictor against every stored official S assignment.
        mismatch=0
        for lo in range(0,len(base),16384):
            mismatch+=int(np.count_nonzero(self.route(base[lo:lo+16384])!=self.labels[lo:lo+16384]))
        assert mismatch==0, f'Rehydrated cuML routing differs for {mismatch} history rows'
        self.preparation['all_history_routing_matches_saved_labels']=True

    def snapshot(self):
        return dict(centers=sha_array(self.centers),labels=sha_array(self.labels),
                    partitions=[dict(ids=sha_array(ids),vectors=sha_array(x)) for ids,x in self.partitions])

    def route(self, query):
        import cupy as cp
        import torch
        # Match KMeansReadFitWriteStage.normalize_embeddings_col_in_df exactly.
        # CuPy norm can differ by an ULP and change boundary assignments.
        tensor=torch.Tensor(cp.asarray(query,dtype=cp.float32))
        q=cp.asarray(tensor / torch.norm(tensor,dim=1,keepdim=True))
        return cp.asnumpy(self.router.predict(q,convert_dtype=False)).astype('i4',copy=False)

    def query(self, query, tau):
        import cupy as cp
        import torch
        torch.cuda.synchronize();start=time.perf_counter()
        labels=self.route(query)
        scores=np.full(len(query),-np.inf,dtype='f4');witness=np.full(len(query),-1,dtype='i8')
        pairs=0
        for c in np.unique(labels):
            qi=np.flatnonzero(labels==c);ids,vectors=self.partitions[c];h=len(ids)
            combined=np.concatenate([vectors,query[qi]])
            maxima,indices=self.kernel(torch.from_numpy(combined),self.batch_size,history_count=h)
            scores[qi]=cp.asnumpy(maxima[h:])
            wi=cp.asnumpy(indices[h:]).astype('i8',copy=False)
            valid=(wi>=0)&(wi<h)&np.isfinite(scores[qi])
            witness[qi[valid]]=ids[wi[valid]]
            pairs+=len(combined)**2
            del maxima,indices,combined
        flags=np.asarray(scores>=tau,dtype=bool)
        torch.cuda.synchronize();elapsed=time.perf_counter()-start
        return flags,elapsed,dict(scores=scores,witness=witness,labels=labels,
            touched_clusters=int(len(np.unique(labels))),dense_matrix_entries=pairs)

    def preflight(self, query, reserve_bytes=2*1024**3):
        import torch
        labels=self.route(query);counts=np.bincount(labels,minlength=self.clusters)
        sizes=np.array([len(x) for _,x in self.partitions]);touched=np.flatnonzero(counts)
        n=int((sizes[touched]+counts[touched]).max());b=min(n,self.batch_size)
        torch.cuda.synchronize();torch.cuda.empty_cache();free,total=torch.cuda.mem_get_info()
        # Official matmul and triangular copy coexist; final vectors and arrays
        # remain resident, plus conservative routing/workspace reserve.
        required=8*n*b+4*n*query.shape[1]+32*n+reserve_bytes
        return dict(fits=required<=free,required_bytes=required,free_bytes=free,total_bytes=total,
            max_combined_cluster=n,history_cluster_sizes=sizes.tolist(),query_cluster_counts=counts.tolist(),
            dense_matrix_entries=sum(int(sizes[c]+counts[c])**2 for c in touched),
            rule='2 FP32 n*min(n,B) blocks + vectors/outputs + 2GiB reserve; native B=1024')

    def audit(self, query, flags, diag, tau):
        # Reference only, excluded from request time; all S members of each
        # routed cluster, FP64 and bounded q/S tiles. Preserve native max(0,...).
        from baseline.incremental_dedup.common import exact_top1
        best=np.full(len(query),-np.inf,dtype='f8')
        for c in np.unique(diag['labels']):
            qi=np.flatnonzero(diag['labels']==c);_,x=self.partitions[c]
            if len(x):best[qi]=np.maximum(0,exact_top1(x,query[qi],dtype='float64',query_tile=32)[0])
        assert np.array_equal(flags,best>=tau)
        finite=np.isfinite(best);error=float(np.abs(best[finite]-diag['scores'][finite]).max()) if finite.any() else 0.
        assert error<5e-6
        return dict(all_same_partition_decisions_match_fp64=True,max_score_error=error)
