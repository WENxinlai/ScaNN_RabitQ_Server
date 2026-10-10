"""Audit completed paired measurements and provenance without running GPU work."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser();p.add_argument('--results',type=Path,required=True);a=p.parse_args();out=a.results
    proof=json.loads((out/'shared_gpu_validation/VALIDATION.json').read_text())
    assert proof['status']=='passed' and proof['cases']==340 and proof['memcheck_errors']==0
    for name,digest in proof['artifact_sha256'].items():
        assert hashlib.sha256((out/'shared_gpu_validation'/name).read_bytes()).hexdigest()==digest
    checks={}
    for ds in ['LAION','SIFT']:
        data=json.loads((out/f'{ds}.json').read_text())
        assert data['status']=='complete' and data['same_index_as_p0']
        assert data['index_fingerprints']==json.loads((ROOT/f'V100/query_optimization/20261008/{ds}.json').read_text())['index_fingerprints']
        for name,digest in data['source_sha256'].items():assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest,name
        histpath=ROOT/data['history']['path'];assert hashlib.sha256(histpath.read_bytes()).hexdigest()==data['history']['sha256']
        hist=json.loads(histpath.read_text())['methods']['cuda_cached_fused']['measurements']
        batches={}
        for b in [1000,10000]:
            rows=[v for v in data['full'] if v['batch_size']==b]
            budgets={v['top_c'] for v in hist if v['batch_size']==b}
            combos={(v['variant'],v['cached']) for v in rows};assert ('reference',False) in combos
            refs={v['top_c']:v for v in rows if v['variant']=='reference' and not v['cached']}
            assert len(refs)==len(budgets)
            for cfg in combos:
                rr=[v for v in rows if (v['variant'],v['cached'])==cfg]
                assert len(rr)==len(budgets) and {v['top_c'] for v in rr}==budgets
                for row in rr:
                    assert row['invalid_ids']==row['duplicate_ids']==0
                    expected=statistics.mean(row['preprocess_group_s'])+statistics.mean(row['pipeline_group_s'])
                    assert abs(row['seconds']-expected)<1e-10 and abs(row['qps']-b/expected)<1e-5
                    assert row['recall_at_10']==refs[row['top_c']]['recall_at_10']
                    if cfg!=('reference',False):assert row['ids_equal'] and row['scores_equal']
            batches[b]={'budgets':len(budgets),'configurations':[list(v) for v in sorted(combos)],'ids_scores_recall_equal':True,'qps_arithmetic_valid':True}
        samples=[json.loads(s) for s in (out/f'{ds}.gpu.jsonl').read_text().splitlines()]
        others=[];memory=[]
        for row in samples:
            for line in row['processes'].splitlines():
                if line.startswith(data['gpu_uuid']+',') and int(line.split(',')[1])!=row['pid']:others.append(line)
            for line in row['gpus'].splitlines():
                fields=[v.strip() for v in line.split(',')]
                if len(fields)>2 and fields[1]==data['gpu_uuid']:memory.append(int(fields[2].split()[0]))
        assert not others,others
        checks[ds]={'batches':batches,'gpu_uuid':data['gpu_uuid'],'monitor_samples':len(samples),'other_gpu_processes':others,'sampled_gpu_memory_peak_MiB':max(memory)}
    queue=json.loads((out/'QUEUE.json').read_text());assert queue['status']=='complete'
    steps=[r for r in queue['steps'] if r['name'] in ['LAION','SIFT']]
    assert [r['name'] for r in steps]==['LAION','SIFT'] and all(r['exit_code']==0 for r in steps)
    assert steps[0]['finished']<=steps[1]['started']
    assert checks['LAION']['gpu_uuid']==checks['SIFT']['gpu_uuid']
    fallback=json.loads((out/'SIFT_B1000_FALLBACK.json').read_text())
    sift=json.loads((out/'SIFT.json').read_text())
    assert fallback['status']=='complete' and fallback['same_index_as_main']
    assert fallback['index_fingerprints']==sift['index_fingerprints']
    assert fallback['gpu_uuid']==sift['gpu_uuid'] and fallback['started']>=sift['finished']
    for name,digest in fallback['source_sha256'].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest,name
    budgets={v['top_c'] for v in sift['full'] if v['batch_size']==1000}
    refs={v['top_c']:v for v in fallback['measurements'] if v['variant']=='reference'}
    optimized=[v for v in fallback['measurements'] if v['variant']=='scan_split']
    assert len(refs)==len(optimized)==len(budgets) and set(refs)=={v['top_c'] for v in optimized}==budgets
    for row in fallback['measurements']:
        assert row['batch_size']==1000 and row['invalid_ids']==row['duplicate_ids']==0
        expected=statistics.mean(row['preprocess_group_s'])+statistics.mean(row['pipeline_group_s'])
        assert abs(row['seconds']-expected)<1e-10 and abs(row['qps']-1000/expected)<1e-5
        assert row['recall_at_10']==refs[row['top_c']]['recall_at_10']
        if row['variant']=='scan_split':
            assert row['ids_equal'] and row['scores_equal'] and row['cached']
            assert abs(row['speedup_vs_reference']-row['qps']/refs[row['top_c']]['qps'])<1e-10
    samples=[json.loads(s) for s in (out/'SIFT_B1000_FALLBACK.gpu.jsonl').read_text().splitlines()]
    assert samples
    for sample in samples:
        for line in sample['processes'].splitlines():
            if line.startswith(fallback['gpu_uuid']+','):assert int(line.split(',')[1])==sample['pid']
    checks['SIFT_b1000_fallback']={'budgets':len(budgets),'same_index':True,'ids_scores_recall_equal':True,
        'speedup_min':min(v['speedup_vs_reference'] for v in optimized),
        'all_points_nonregressing':all(v['speedup_vs_reference']>=1 for v in optimized),'monitor_samples':len(samples)}
    result={'status':'passed','datasets':checks,'correctness_cases':340,'memcheck_errors':0,'same_gpu_sequential_processes':True,'note':'GPU process checks are sampled. Other GPUs and CPU jobs may be active. No new CAGRA run; original query and first-round implementations retained.'}
    (out/'VALIDATION.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()
