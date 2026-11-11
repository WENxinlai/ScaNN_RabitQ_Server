"""Validate cache reuse and connectivity inputs without performance claims."""
import argparse
from pathlib import Path
import tempfile
import numpy as np
from baseline.dedup_extensions.validate import fixture
from baseline.incremental_dedup.common import ROOT, write_json


def main():
    p=argparse.ArgumentParser()
    p.add_argument('method', choices=['semhash','semdedup'])
    p.add_argument('--output', type=Path, required=True)
    a=p.parse_args();base,q,truth=fixture();checks=[]
    if a.method=='semhash':
        from baseline.dedup_extensions.retest_adapters import DegreeSemHashRunner
        for degree in [4,8,16]:
            runner=DegreeSemHashRunner(base,degree)
            for budget in [64,128,256,512,1024]:
                flags,_,diag=runner.query(q,budget,.95)
                assert np.array_equal(flags,truth)
                assert len(runner.instance.index.backend.index)==len(base)
                assert runner.instance.index.backend.index.expansion_search==budget
                assert np.all(diag['witness'][flags]<len(base))
            checks.append(dict(connectivity=degree,five_budgets_match_full_truth=True))
    else:
        from baseline.dedup_extensions.retest_adapters import CachedSemDeDupRunner
        cache=ROOT/'.cache/semantic_dedup_incremental'/a.output.parent.name
        cache.mkdir(parents=True,exist_ok=True)
        for k in [1,4]:
            folder=Path(tempfile.mkdtemp(prefix=f'validation_k{k}_',dir=cache))/'index'
            runner=CachedSemDeDupRunner(base,k,folder,iterations=5)
            fingerprint=runner.snapshot()
            for qq in [q,q[::-1].copy(),q[:16]]:
                flags,_,diag=runner.query(qq,.95)
                audit=runner.audit(qq,flags,diag,.95)
                assert np.array_equal(flags,(qq.astype('f8')@base.astype('f8').T).max(1)>=.95)
                assert runner.snapshot()==fingerprint
            # Threshold equality and a forced empty-history partition.
            import torch
            rows=np.array([['S0','0'],['Q0','1'],['Q1','2'],['Q2','3']])
            vectors=torch.tensor([[1.,0.],[1.,0.],[0.,1.],[0.,1.]])
            runner.job.args.history_count=1
            scores=runner.job.semdedup(rows,vectors,'cuda').numpy()[1:]
            assert (scores>=1).tolist()==[True,False,False]
            runner.job.args.history_count=0
            assert np.isneginf(runner.job.semdedup(rows,vectors,'cuda').numpy()).all()
            checks.append(dict(clusters=k,independent_batches=3,cache_unchanged=True,
                Q_Q_excluded=True,threshold_equality=True,empty_history=True,**audit))
    write_json(a.output,dict(status='passed',method=a.method,checks=checks))


if __name__=='__main__':main()
