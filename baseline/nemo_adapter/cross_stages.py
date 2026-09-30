"""Native NeMo KMeans setup/filter stages, with explicit cross-pair adaptation."""
import time
from pathlib import Path
import numpy as np
import torch
import cupy as cp
import pandas as pd
from pylibraft.common import Handle
from nemo_curator.stages.deduplication.semantic.kmeans import KMeansReadFitWriteStage
from nemo_curator.stages.deduplication.semantic.identify_duplicates import IdentifyDuplicatesStage
from nemo_curator.stages.text.deduplication.removal import TextDuplicatesRemovalStage
from nemo_curator.tasks import FileGroupTask, DocumentBatch


def native_cluster(xb, xq, clusters, iterations, seed):
    stage = KMeansReadFitWriteStage('id', 'embeddings', '/tmp/unused_cross_stage', 'parquet',
        n_clusters=clusters, max_iter=iterations, random_state=seed)
    stage._raft_handle = Handle()
    stage.setup()
    # Torch/CuPy streams must see completed input transfers.
    torch.cuda.synchronize()
    xcp, qcp = cp.asarray(xb), cp.asarray(xq)
    labels = stage.kmeans.fit_predict(xcp).astype(cp.int32)
    qlabels = stage.kmeans.predict(qcp).astype(cp.int32)
    cp.cuda.runtime.deviceSynchronize()
    return stage, torch.from_dlpack(labels).long(), torch.from_dlpack(qlabels).long()


def cross_pairwise(xb, xq, labels, qlabels, clusters):
    """Cross-only extension of NeMo's blocked pairwise GEMM, no query-query edges."""
    order = torch.argsort(labels, stable=True)
    qorder = torch.argsort(qlabels, stable=True)
    offsets = torch.cat([torch.zeros(1,device='cuda',dtype=torch.long),torch.bincount(labels,minlength=clusters).cumsum(0)]).cpu().tolist()
    qoffsets = torch.cat([torch.zeros(1,device='cuda',dtype=torch.long),torch.bincount(qlabels,minlength=clusters).cumsum(0)]).cpu().tolist()
    scores = torch.full((len(xq),), -torch.inf, device='cuda')
    witness = torch.full((len(xq),), -1, device='cuda',dtype=torch.long)
    for c in range(clusters):
        bids = order[offsets[c]:offsets[c+1]]
        qids = qorder[qoffsets[c]:qoffsets[c+1]]
        if not len(bids) or not len(qids): continue
        for qs in qids.split(1024):
            best = torch.full((len(qs),), -torch.inf, device='cuda')
            ids = torch.full((len(qs),), -1, device='cuda',dtype=torch.long)
            for bs in bids.split(32768):
                v,i = (xq[qs] @ xb[bs].T).max(1)
                better = v > best
                ids = torch.where(better,bs[i],ids)
                best = torch.maximum(best,v)
            scores[qs],witness[qs] = best,ids
    return scores,witness


def filter_native(score_file, query, tau, folder):
    folder=Path(folder); folder.mkdir(parents=True,exist_ok=False)
    duplicate_dir=folder/'duplicates'; duplicate_dir.mkdir()
    stage=IdentifyDuplicatesStage(output_path=str(duplicate_dir),eps=1.0-tau)
    task=FileGroupTask(dataset_name='cross_query', data=[str(score_file)])
    results=stage.process_batch([task])
    delete_ids=np.concatenate([pd.read_parquet(p)['id'].to_numpy(dtype='int64') for t in results for p in t.data])
    # Original base remains unchanged. Filter only query records by their local ID.
    records=pd.DataFrame({'id':np.arange(len(query),dtype='int64')})
    remove=TextDuplicatesRemovalStage(str(duplicate_dir),id_field='id')
    retained=remove.process(DocumentBatch(dataset_name='cross_query',data=records)).to_pandas()['id'].to_numpy(dtype='int64')
    np.savez(folder/'retained.npz',ids=retained,embeddings=query[retained])
    np.save(folder/'removed_ids.npy',delete_ids)
    return delete_ids,retained
