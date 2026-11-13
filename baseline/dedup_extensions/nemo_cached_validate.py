"""Correctness checks for fixed-history NeMo, with no benchmark claims."""
import argparse
import os
from pathlib import Path
import tempfile
import numpy as np
from baseline.incremental_dedup.common import ROOT, normalize, write_json


def main(output, dimension=128):
    import cupy as cp
    import torch
    from baseline.dedup_extensions.nemo_cached_adapter import CachedNeMoRunner
    os.sched_setaffinity(0,set(range(8,16)))
    rng=np.random.default_rng(100)
    base=normalize(rng.normal(size=(256,dimension)));base=np.concatenate([base,base[:1]])
    novel=normalize(rng.normal(size=(16,dimension)));q=np.concatenate([base[:16],novel,novel])
    cache=ROOT/'.cache/semantic_dedup_incremental'/output.parent.name
    cache.mkdir(parents=True,exist_ok=True);checks=[]
    for k in [1,4]:
        folder=Path(tempfile.mkdtemp(prefix=f'validation_k{k}_',dir=cache))/'index'
        runner=CachedNeMoRunner(base,k,folder,iterations=5,batch_size=32)
        for qq in [q,q[::-1].copy(),q[:17]]:
            flags,_,diag=runner.query(qq,.95)
            audit=runner.audit(qq,flags,diag,.95)
            assert np.array_equal(flags,(qq.astype('f8')@base.astype('f8').T).max(1)>=.95)
            assert runner.snapshot()==runner.fingerprint
            checks.append(dict(k=k,queries=len(qq),**audit))
        # Inclusive threshold, duplicated S rows, Q-Q-only duplicates, empty S.
        vectors=torch.tensor([[1.,0.],[1.,0.],[1.,0.],[0.,1.],[0.,1.]])
        scores,ids=runner.kernel(vectors,2,history_count=2)
        assert (cp.asnumpy(scores[2:])>=1).tolist()==[True,False,False]
        scores,_=runner.kernel(vectors,2,history_count=0)
        assert np.isneginf(cp.asnumpy(scores)).all()
        # Check cached ordering against official rank on unsorted metadata.
        import cudf
        from nemo_curator.stages.deduplication.semantic.ranking import RankingStrategy
        metadata=cudf.DataFrame({'source':[1,0,1,0],'id':[258,3,257,1]})
        ranked=RankingStrategy.metadata_based(['source','id'],ascending=[True,True]).rank_cluster(metadata)
        assert ranked['id'].to_numpy().tolist()==[1,3,257,258]
    write_json(output,dict(status='passed',dimension=dimension,checks=checks,official_kmeans_stage_used=True,
        original_pairwise_blocks_used=True,all_history_assignment_restore_verified=True,
        inclusive_threshold=True,Q_Q_only_duplicates_kept=True,duplicate_S_retained=True,
        empty_history=True,source_id_ranking_verified=True,performance_measurements=False,
        validation_gpu=os.environ.get('CUDA_VISIBLE_DEVICES')))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--dimension',type=int,default=128)
    args=p.parse_args();main(args.output.resolve(),args.dimension)
