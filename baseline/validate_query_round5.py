"""Audit round-5 results, complete budget coverage, correctness and provenance."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics as st

ROOT=Path(__file__).resolve().parents[1]
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def read(path):return json.loads(path.read_text())

def main():
    p=argparse.ArgumentParser();p.add_argument('--results',type=Path,required=True);a=p.parse_args();out=a.results.resolve()
    tests=read(out/'CORRECTNESS.json');mem=read(out/'MEMCHECK_CORRECTNESS.json')
    assert tests['status']==mem['status']=='passed' and tests['count']==mem['count']==726
    assert 'ERROR SUMMARY: 0 errors' in (out/'memcheck.log').read_text()
    assert 'RACECHECK SUMMARY: 0 hazards' in (out/'racecheck.log').read_text()
    assert 'ERROR SUMMARY: 0 errors' in (out/'synccheck.log').read_text()
    for name in ['RACECHECK','SYNCCHECK']:
        result=read(out/f'{name}_CORRECTNESS.json');assert result['status']=='passed' and result['count']==147
    queue=read(out/'QUEUE.json');assert queue['status']=='complete'
    steps=queue['steps'];assert [v['name'] for v in steps]==['memcheck','racecheck','synccheck','LAION','SIFT']
    assert all(v['exit_code']==0 for v in steps)
    assert all(x['finished']<=y['started'] for x,y in zip(steps,steps[1:]))
    preserved=read(out/'REFERENCE_PRESERVATION.json')
    for name,item in preserved['files'].items():assert sha(ROOT/name)==item['sha256'] and item['unchanged_from_head']
    datasets={}
    for ds in ['LAION','SIFT']:
        r=read(out/f'{ds}.json');assert r['status']=='complete' and r['same_index_as_p0']
        assert r['gpu_uuid']==queue['gpu_uuid'] and r['physical_gpu']==queue['physical_gpu']
        assert r['index_fingerprints']==read(ROOT/f'V100/query_optimization/20261008/{ds}.json')['index_fingerprints']
        for name,digest in r['source_sha256'].items():assert sha(ROOT/name)==digest,name
        path=ROOT/r['history']['path'];assert sha(path)==r['history']['sha256']
        hist=read(path)['methods']['cuda_cached_fused']['measurements']
        batches={}
        for b in [1000,10000]:
            budgets={v['top_c'] for v in hist if v['batch_size']==b};rows=[v for v in r['full'] if v['batch_size']==b]
            refs={v['top_c']:v for v in rows if v['variant']=='reference'};assert set(refs)==budgets
            s=r['selections'][str(b)];prev={v['top_c']:v for v in rows if v['variant']==s['previous']}
            for variant in {v['variant'] for v in rows}:
                rr=[v for v in rows if v['variant']==variant]
                assert len(rr)==len(budgets) and {v['top_c'] for v in rr}==budgets
            final=[v for v in rows if v['variant']==s['final_variant']]
            assert len(final)==len(budgets)
            assert all(v['qps']>=prev[v['top_c']]['qps'] for v in final)
            assert all(v['qps']>=refs[v['top_c']]['qps'] for v in final)
            candidate=[v for v in rows if v['variant']==s['tile_winner']]
            accepted=s['tile_winner']!=s['previous'] and all(v['qps']>=prev[v['top_c']]['qps'] for v in candidate)
            assert s['accepted']==accepted
            assert s['final_variant']==(s['tile_winner'] if accepted else s['previous'])
            for row in rows:
                expected=st.mean(row['preprocess_group_s'])+st.mean(row['pipeline_group_s'])
                assert abs(expected-row['seconds'])<1e-10 and abs(row['qps']-b/expected)<1e-5
                assert row['invalid_ids']==row['duplicate_ids']==0 and row['recall_at_10']==refs[row['top_c']]['recall_at_10']
                if row['variant']!='reference':assert row['ids_equal'] and row['scores_equal']
            # Ablation outputs must agree too, even for slow/unselected candidates.
            for row in [v for v in r['ablation'] if v['batch_size']==b]:
                assert row['invalid_ids']==row['duplicate_ids']==0
                assert row['recall_at_10']==refs[row['top_c']]['recall_at_10']
                if row['variant']!='reference':assert row['ids_equal'] and row['scores_equal']
            batches[b]={'budgets':len(budgets),'final':s['final_variant'],'new_candidate_accepted':accepted,'outputs_equal':True,'no_regression_vs_round3':True}
        samples=[json.loads(line) for line in (out/f'{ds}.gpu.jsonl').read_text().splitlines()];assert samples
        for sample in samples:
            for line in sample['processes'].splitlines():
                if line.startswith(r['gpu_uuid']+','):assert int(line.split(',')[1])==sample['pid'],line
        datasets[ds]={'batches':batches,'monitor_samples':len(samples),'other_gpu_processes_detected':False}
    sources=read(out/'PLOT_SOURCES.json')
    for item in sources.values():assert sha(ROOT/item['path'])==item['sha256']
    artifacts={str(p.relative_to(out)):sha(p) for p in out.iterdir() if p.suffix in ('.json','.jsonl','.log','.png','.csv') and p.name!='VALIDATION.json'}
    result={'status':'passed','correctness_cases':726,'memcheck_errors':0,'racecheck_hazards':0,'synccheck_errors':0,'same_gpu_sequential':True,'gpu_uuid':queue['gpu_uuid'],'datasets':datasets,'artifact_sha256':artifacts,'note':'GPU monitoring is sampled; other GPU/CPU workloads may exist. CAGRA and other baselines are historical, not retested.'}
    (out/'VALIDATION.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({'status':'passed','datasets':datasets},indent=2))

if __name__=='__main__':main()
