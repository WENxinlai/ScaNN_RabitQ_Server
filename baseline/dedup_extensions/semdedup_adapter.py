"""Original Faiss clustering/sorting/pairwise with disclosed Q-row mask."""
import importlib.util
import logging
from pathlib import Path
import sys
import time
from types import SimpleNamespace
import numpy as np

from baseline.incremental_dedup.common import precision
from baseline.dedup_extensions.prepare_sources import CACHE


def load_modules():
    folder=CACHE/'semdedup_patched'
    for path in [folder,folder/'clustering']:
        if str(path) not in sys.path: sys.path.insert(0,str(path))
    loaded=[]
    for name,file in [('official_centroids',folder/'clustering/clustering.py'),
                      ('official_sort',folder/'clustering/sort_clusters.py'),
                      ('official_dedup',folder/'semdedup.py')]:
        spec=importlib.util.spec_from_file_location(name,file)
        mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);loaded.append(mod)
    return loaded


class SemDeDupRunner:
    def __init__(self, base):
        import torch
        precision()
        self.base=base
        self.cluster,self.sort,self.dedup=load_modules()
        self.logger=logging.getLogger('semdedup');self.logger.addHandler(logging.NullHandler())
        assert torch.cuda.is_available()
        self.preparation=dict(build_s=0.,original_vectors_location='CPU normalized FP32; per-cluster GPU upload timed',
                              original_vectors_bytes=int(base.nbytes),device='GPU clustering and pairwise; CPU ranking')

    def query(self, query, clusters, tau, folder, iterations=100):
        import torch
        torch.cuda.synchronize();start=time.perf_counter()
        folder=Path(folder);folder.mkdir(parents=True,exist_ok=False)
        vectors=np.concatenate([self.base,query]).astype('f4',copy=False)
        paths=np.array([f'row:{i}' for i in range(len(vectors))])
        kmeans=self.cluster.compute_centroids(vectors,ncentroids=clusters,niter=iterations,seed=1234,
            Kmeans_with_cos_dist=True,save_folder=str(folder/'clusters'),logger=self.logger,verbose=False)
        self.last_cluster_parameters=dict(spherical=True,niter=iterations,seed=1234,
            max_points_per_centroid=int(kmeans.cp.max_points_per_centroid),
            training_rows_upper_bound=min(len(vectors),clusters*int(kmeans.cp.max_points_per_centroid)))
        self.sort.assign_and_sort_clusters(vectors,paths,sim_metric='cosine',keep_hard=True,
            kmeans_with_cos_dist=True,save_folder=str(folder/'clusters'),
            sorted_clusters_file_loc=str(folder/'sorted'),cluster_ids=range(clusters),logger=self.logger)
        scores=np.full(len(query),-np.inf,dtype='f4')
        labels=np.load(folder/'clusters/nearest_cent.npy')
        job=self.dedup.SemDeDupJob(SimpleNamespace(seed=1234),0)
        for c in range(clusters):
            rows=np.load(folder/f'sorted/cluster_{c}.npy')
            if len(rows)==0: continue
            all_ids=rows[:,1].astype('i8')
            # Explicit history-first/source-ID rank; all IDs remain present.
            order=np.argsort(all_ids,kind='stable');rows=rows[order];all_ids=all_ids[order]
            history_count=int((all_ids<len(self.base)).sum())
            job.args.history_count=history_count
            reps=torch.from_numpy(vectors[all_ids])
            result=job.semdedup(rows,reps,'cuda').numpy()
            qi=all_ids[history_count:]-len(self.base)
            scores[qi]=result[history_count:]
        flags=scores>=tau  # shared inclusive threshold, official original uses >
        np.save(folder/'q_flags.npy',flags)
        # Include output materialization and readback in full batch cost.
        flags=np.load(folder/'q_flags.npy')
        torch.cuda.synchronize();elapsed=time.perf_counter()-start
        return flags,elapsed,dict(scores=scores,labels=labels)
