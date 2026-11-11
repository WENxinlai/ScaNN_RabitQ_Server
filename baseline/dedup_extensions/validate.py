"""Small semantic-rule and official-pipeline checks before formal measurements."""
import argparse
import json
import os
from pathlib import Path
import tempfile
import numpy as np

from baseline.incremental_dedup.common import precision, write_json
from baseline.dedup_extensions.prepare_sources import CACHE, OUT


def fixture():
    rng=np.random.default_rng(100)
    base=rng.normal(size=(256,128)).astype('f4')
    base/=np.linalg.norm(base,axis=1,keepdims=True)
    novel=rng.normal(size=(16,128)).astype('f4')
    novel/=np.linalg.norm(novel,axis=1,keepdims=True)
    q=np.concatenate([base[:16],novel,novel])
    truth=(q.astype('f8')@base.astype('f8').T).max(1)>=.95
    assert truth.tolist()==[True]*16+[False]*32
    return base,q,truth


def main():
    p=argparse.ArgumentParser();p.add_argument('method',choices=['semhash','semdedup','nemo']);a=p.parse_args()
    base,q,truth=fixture();results=[]
    if a.method=='semhash':
        from baseline.dedup_extensions.semhash_adapter import SemHashRunner
        runner=SemHashRunner(base)
        for budget in [64,128,256,512,1024]:
            flags,_,diag=runner.query(q,budget,.95)
            assert np.array_equal(flags,truth)
            assert len(runner.instance.index.items)==len(base)
            assert np.all(diag['witness'][flags]<len(base))
            results.append(dict(expansion_search=budget,decisions_match=True))
        # Distinct records with identical vectors remain separate members of S.
        repeated=SemHashRunner(np.concatenate([base,base[:1]]))
        assert len(repeated.instance.index.items)==257
        audit=dict(preparation=runner.preparation,original_source_unmodified=True)
    else:
        import torch
        precision()
        if a.method=='semdedup':
            from baseline.dedup_extensions.semdedup_adapter import SemDeDupRunner
            runner=SemDeDupRunner(base)
            # Full native clustering/sorting plus patched original dense kernel.
            for k in [1,4]:
                folder=Path(tempfile.mkdtemp(prefix='semdedup_rules_',dir=CACHE))/'trial'
                flags,_,diag=runner.query(q,k,.95,folder,iterations=5)
                labels=diag['labels'];expected=[]
                for i,x in enumerate(q):
                    subset=base[labels[:len(base)]==labels[len(base)+i]]
                    expected.append(bool(len(subset) and (subset.astype('f8')@x.astype('f8')).max()>=.95))
                assert np.array_equal(flags,expected)
                assert not flags[16:].any()
                if k==1: assert np.array_equal(flags,truth)
                results.append(dict(clusters=k,decisions_match_same_cluster_exact=True))
            # Equality and Q-only cluster must obey inclusive cross-only rule.
            job=runner.dedup.SemDeDupJob(type('Args',(),{'seed':100,'history_count':1})(),0)
            x=torch.tensor([[1.,0.],[1.,0.],[0.,1.],[0.,1.]])
            rows=np.array([[str(i),i] for i in range(4)])
            values=job.semdedup(rows,x,'cuda').numpy()[1:]
            assert (values>=1).tolist()==[True,False,False]
            job.args.history_count=0
            assert np.isneginf(job.semdedup(rows,x,'cuda').numpy()).all()
            audit=dict(device='GPU',inclusive_threshold=True,Q_Q_excluded=True)
        else:
            import pandas as pd
            from nemo_curator.stages.deduplication.semantic.pairwise import pairwise_cosine_similarity_batched
            from baseline.incremental_dedup.nemo_native import write_embeddings,init_ray,execute
            x=torch.tensor([[1.,0.],[1.,0.],[0.,1.],[0.,1.]],device='cuda')
            for batch in [1,2,8]:
                values,_=pairwise_cosine_similarity_batched(x,batch,history_count=1)
                assert (values.get()[1:]>=1).tolist()==[True,False,False]
            folder=Path(tempfile.mkdtemp(prefix='nemo_rules_',dir=CACHE))
            history=folder/'history';write_embeddings(history,base,np.arange(len(base)),0)
            client=init_ray(folder.name)
            try:
                for k in [1,4]:
                    dest=folder/f'k{k}'
                    flags,_,_,_=execute(history,q,len(base)+np.arange(len(q)),dest,k,32,.95,max_iter=5)
                    # Audit source separation on every query output, and full-S
                    # truth when a single cluster includes all historical rows.
                    frames=[pd.read_parquet(f) for f in (dest/'native/pairwise_results').glob('*.parquet')]
                    df=pd.concat(frames).set_index('id').loc[len(base)+np.arange(len(q))]
                    assert np.array_equal(flags,df.cosine_sim_score.to_numpy()>=.95)
                    assert np.all(df.loc[flags,'max_id'].to_numpy()<len(base))
                    assert not flags[16:].any()
                    if k==1: assert np.array_equal(flags,truth)
                    results.append(dict(clusters=k,complete_official_workflow=True,Q_Q_excluded=True))
            finally: client.stop()
            audit=dict(device='GPU',inclusive_threshold=True,full_workflow_verified=True)
    write_json(OUT/f'{a.method}_VALIDATION.json',dict(status='passed',method=a.method,
        fixture=dict(history=len(base),queries=len(q),positive=16,Q_Q_only_negative=32),
        checks=results,audit=audit,pid=os.getpid()))
    print(a.method,'VALIDATION PASSED',flush=True)


if __name__=='__main__':main()
