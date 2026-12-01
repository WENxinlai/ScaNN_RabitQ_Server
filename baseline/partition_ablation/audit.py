"""Post-run integrity checks and independent sampled FP64 assignment checks."""
import hashlib
import json
import math
import numpy as np
from .common import ROOT,RUN,CACHE,BASE,dump,sha


def main():
    assert json.loads((RUN/'PROGRESS.json').read_text())['status']=='complete'
    for name,h in json.loads((RUN/'SOURCE_LOCK.json').read_text()).items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==h,name
    history=json.loads((ROOT/'V100/index_build_optimization/20260922/T2I.json').read_text())['methods']['cuda_cached_fused']['measurements']
    x=np.memmap(BASE,dtype='<f4',offset=8,shape=(1000000,200))
    selected=np.random.default_rng(101).choice(len(x),1024,replace=False)
    sample=x[selected].astype('f8');sq=(sample*sample).sum(1);records=[];initial=set();points=0
    for method in ('ordinary','spherical','anisotropic','balanced'):
        first=None;changes=[]
        for repeat in range(3):
            b=json.loads((RUN/f'{method}_build_{repeat}.json').read_text())
            assert b['status']=='complete' and b['partition_s']>0
            e=json.loads((RUN/f'{method}_build_{repeat}_EXECUTION.json').read_text())
            assert e['exit_code']==0 and not e['contamination']
            z=np.load(CACHE/f'{method}_{repeat}.npz');c=z['centers'];labels=z['labels']
            assert sha(c)==b['centers_sha256'] and sha(labels)==b['labels_sha256']
            assert np.array_equal(np.bincount(labels,minlength=2000),b['cluster_counts'])
            if method!='balanced':initial.add(b['input']['initial_centers_sha256'])
            if first is None:first=labels.copy()
            changes.append(float((labels!=first).mean()))
            cd=c.astype('f8');dot=sample@cd.T
            loss=sq[:,None]+(cd*cd).sum(1)[None,:]-2*dot
            if method=='anisotropic':
                eta=(.01/sq)/((1-.01/sq)/199)
                loss+=(eta[:,None]-1)*(sq[:,None]-dot)**2/sq[:,None]
            regret=loss[np.arange(len(selected)),labels[selected]]-loss.min(1)
            assert regret.max()<2e-6,(method,repeat,regret.max())
            records.append(dict(method=method,repeat=repeat,sampled_rows=len(selected),
                fp64_assignment_max_regret=float(regret.max()),different_argmin=int((labels[selected]!=loss.argmin(1)).sum())))
        q=json.loads((RUN/f'{method}_query.json').read_text());assert q['status']=='complete'
        e=json.loads((RUN/f'{method}_query_EXECUTION.json').read_text());assert e['exit_code']==0 and not e['contamination']
        for batch in (1000,10000):
            expected=sorted({v['top_c'] for v in history if v['batch_size']==batch})
            for route in (('ip','l2') if method in ('ordinary','balanced') else ('ip',)):
                rows=[r for r in q['full'] if r['batch']==batch and r['route']==route]
                assert sorted(r['top_c'] for r in rows)==expected
                for r in rows:
                    assert math.isclose(r['qps'],batch/np.mean(r['groups_s']),rel_tol=1e-10)
                    assert r['recall']<=r['candidate_coverage']+1e-6
                    assert 0<=r['recall']<=1 and 0<r['scanned_mean']<=1000000
                    points+=1
        dump(RUN/f'{method}_REPEAT_VARIATION.json',dict(label_fraction_different_from_repeat0=changes,
             note='Unaligned raw label-ID differences, not permutation-invariant partition differences. Same initialization for controlled methods; FP32 atomic summation can change iterated results. Native balanced initialization is separate. Query evaluation uses repeat0.'))
    assert len(initial)==1 and points==300
    dump(RUN/'AUDIT.json',dict(status='passed',fresh_builds=12,query_points=points,
        same_controlled_initial_centers=True,full_historical_budget_coverage=True,
        qps_arithmetic=True,no_sampled_gpu_competition=True,source_lock_verified=True,
        fp64_assignment_checks=records))
    print('AUDIT PASSED: 12 builds, 300 points, 12 sampled FP64 assignment checks')


if __name__=='__main__':main()
