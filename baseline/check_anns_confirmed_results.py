"""Check recorded protocol, timing arithmetic and validity without rerunning GPUs."""
import json
import math
from pathlib import Path
import statistics

ROOT=Path(__file__).resolve().parents[1]/'V100/anns_confirmed'


def selected_path(dataset, method):
    selection=ROOT/'RUN_SELECTION.json'
    paths=json.loads(selection.read_text())['files'] if selection.exists() else {}
    return ROOT/paths.get(f'{dataset}/{method}',f'{dataset}/{method}.json')


def main():
    report={'passed':False,'runs':[]}
    for dataset,dim in [('SIFT',128),('T2I',200)]:
        hashes=set()
        for method in ['ours','cagra','ggnn']:
            path=selected_path(dataset,method)
            r=json.loads(path.read_text())
            assert r['status']=='complete' and r['task']=='independent_query_anns'
            assert r['metric']=='cosine' and r['algorithm']==method
            assert r['base_shape']==[1000000,dim] and r['query_shape']==[10000,dim]
            hashes.add((r['base_sha256'],r['query_sha256']))
            gt=r['ground_truth']
            assert gt['k']==10 and gt['excludes_self'] is False and gt['tf32'] is False
            assert gt['base_sha256']==r['base_sha256'] and gt['query_sha256']==r['query_sha256']
            assert gt['fp64_check']['valid'] and gt['fp64_check']['recall_at_10']==1.
            assert r['timing']['warmups']==2 and r['timing']['groups']==3 and r['timing']['repeats_per_group']==3
            assert len(r['builds'])==3
            assert math.isclose(r['build_mean_s'],statistics.mean(b['seconds'] for b in r['builds']))
            summary={'file':str(path.relative_to(ROOT)),'build_mean_s':r['build_mean_s'],'batches':{}}
            for batch in [1000,10000]:
                rows=[p for p in r['measurements'] if p['batch_size']==batch]
                assert rows
                noisy=[]
                for p in rows:
                    assert p['valid'] and p['invalid_ids']==p['duplicate_ids']==0
                    assert 0<=p['recall_at_10']<=1 and p['seconds']>0
                    assert math.isclose(p['qps'],batch/p['seconds'],rel_tol=1e-9)
                    if method=='ours':
                        prep,pipe=p['preprocess_group_seconds'],p['pipeline_group_seconds']
                        assert len(prep)==len(pipe)==3
                        assert math.isclose(p['seconds'],statistics.mean(prep)+statistics.mean(pipe))
                        groups=pipe
                    else:
                        groups=p['group_seconds']
                        assert len(groups)==3 and math.isclose(p['seconds'],statistics.mean(groups))
                    assert min(groups)>0
                    cv=statistics.stdev(groups)/statistics.mean(groups)
                    if cv>.2:
                        noisy.append({'params':p['params'],'group_cv':cv,'group_seconds':groups})
                summary['batches'][str(batch)]={
                    'points':len(rows),'points_in_view':sum(.85<=p['recall_at_10']<=.99 for p in rows),
                    'recall_min':min(p['recall_at_10'] for p in rows),
                    'recall_max':max(p['recall_at_10'] for p in rows),'group_cv_over_20_percent':noisy}
            report['runs'].append(summary)
        assert len(hashes)==1, 'Methods used different data'
    report['passed']=True
    (ROOT/'VALIDATION.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
