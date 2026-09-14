"""Check recorded protocol, timing arithmetic and validity without rerunning GPUs."""
import argparse
import json
import math
from pathlib import Path
import statistics

ROOT=Path(__file__).resolve().parents[1]/'V100/anns_confirmed'


def selected_path(dataset, method, root=None):
    root=ROOT if root is None else Path(root)
    selection=root/'RUN_SELECTION.json'
    paths=json.loads(selection.read_text())['files'] if selection.exists() else {}
    return root/paths.get(f'{dataset}/{method}',f'{dataset}/{method}.json')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=ROOT)
    parser.add_argument('--datasets',nargs='+',choices=['SIFT','T2I','LAION'],default=['SIFT','T2I'])
    args=parser.parse_args()
    root=args.root
    report={'passed':False,'runs':[]}
    for dataset in args.datasets:
        dim={'SIFT':128,'T2I':200,'LAION':512}[dataset]
        hashes=set(); gt_hashes=set(); source_hashes=set(); devices=set()
        for method in ['ours','cagra','ggnn']:
            path=selected_path(dataset,method,root)
            r=json.loads(path.read_text())
            assert r['status']=='complete' and r['task']=='independent_query_anns'
            assert r['metric']=='cosine' and r['algorithm']==method
            assert r['base_shape']==[1000000,dim] and r['query_shape']==[10000,dim]
            hashes.add((r['base_sha256'],r['query_sha256']))
            gt=r['ground_truth']
            if dataset=='LAION':
                assert r['protocol']=='LAION_user_confirmed_2026_09_14'
                gt_hashes.add(gt['neighbors_sha256'])
                assert gt['base_tile']==65536 and gt['query_tile']==128
                assert r['data_manifest']['direction']=='text_to_image'
                source_hashes.add(tuple(sorted(r['source_sha256'].items())))
                devices.add(r['cuda_visible_devices'])
                for label in ['base','query']:
                    info=r['data_manifest']['files'][label]
                    assert info['nonfinite_elements']==info['zero_rows']==0
                    assert info['normalized_sha256']==r[f'{label}_sha256']
                expected={
                    'ours':dict(clusters=2000,max_iters=100,T=.1,seed=100,bits_per_dim=8,
                                rounding='floor',t_candidates=128,quantize_chunk=1000),
                    'cagra':dict(metric='sqeuclidean',graph_degree=32,intermediate_graph_degree=64,
                                 build_algo='nn_descent',nn_descent_niter=20),
                    'ggnn':dict(k_build=32,tau_build=.5,refinement_iterations=2)}[method]
                assert all(b['details']['build_params']==expected for b in r['builds'])
                assert math.isclose(r['build_stdev_s'],statistics.stdev(b['seconds'] for b in r['builds']))
                for failed in r.get('failed_settings',[]):
                    assert failed['status']=='resource_limit' and 'qps' not in failed
                    assert failed['recovery_check']['valid']

            assert gt['k']==10 and gt['excludes_self'] is False and gt['tf32'] is False
            assert gt['base_sha256']==r['base_sha256'] and gt['query_sha256']==r['query_sha256']
            assert gt['fp64_check']['valid'] and gt['fp64_check']['recall_at_10']==1.
            assert r['timing']['warmups']==2 and r['timing']['groups']==3 and r['timing']['repeats_per_group']==3
            assert len(r['builds'])==3
            assert math.isclose(r['build_mean_s'],statistics.mean(b['seconds'] for b in r['builds']))
            summary={'file':str(path.relative_to(root)),'build_mean_s':r['build_mean_s'],'batches':{}}
            for batch in [1000,10000]:
                rows=[p for p in r['measurements'] if p['batch_size']==batch]
                assert rows
                keys=[json.dumps(p['params'],sort_keys=True) for p in rows]
                assert len(keys)==len(set(keys)), 'Repeated setting on selected run'
                noisy=[]; noisy_preprocess=[]
                for p in rows:
                    assert p['valid'] and p['invalid_ids']==p['duplicate_ids']==0
                    assert 0<=p['recall_at_10']<=1 and p['seconds']>0
                    assert math.isclose(p['qps'],batch/p['seconds'],rel_tol=1e-9)
                    if method=='ours':
                        prep,pipe=p['preprocess_group_seconds'],p['pipeline_group_seconds']
                        assert len(prep)==len(pipe)==3
                        assert math.isclose(p['seconds'],statistics.mean(prep)+statistics.mean(pipe))
                        groups=pipe
                        prep_cv=statistics.stdev(prep)/statistics.mean(prep)
                        if prep_cv>.2:
                            noisy_preprocess.append({'params':p['params'],'group_cv':prep_cv,'group_seconds':prep})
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
                    'recall_max':max(p['recall_at_10'] for p in rows),'group_cv_over_20_percent':noisy,
                    'preprocess_group_cv_over_20_percent':noisy_preprocess}
            report['runs'].append(summary)
        assert len(hashes)==1, 'Methods used different data'
        if dataset=='LAION':
            assert len(gt_hashes)==1, 'Methods used different GT'
            assert len(source_hashes)==1, 'Methods used different benchmark source versions'
            assert len(devices)==1, 'Methods used different visible devices'
    report['passed']=True
    (root/'VALIDATION.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
