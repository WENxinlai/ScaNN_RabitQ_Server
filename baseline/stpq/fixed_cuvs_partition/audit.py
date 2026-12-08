"""Post-run evidence checks, independent of the worker's in-memory aggregates."""
import math
from .common import *

def main():
    lock=json.loads((OUT/'SOURCE_LOCK.json').read_text())
    assert all(file_sha(p)==h for p,h in lock['hashes'].items())
    assert file_sha(CACHE/'libfixed.so')==lock['binary_sha']
    original=json.loads((OUT/'setup/BUILD.json').read_text())['changes']
    assert all(file_sha(ROOT/'cuvs_rabitq/cpp/src/neighbors'/p)==v['original_sha'] for p,v in original.items())
    assert json.loads((OUT/'setup/CORRECTNESS.json').read_text())['status']=='pass'
    trials=0;points=0;groups=0;route_diffs=0
    for ds in CONFIG:
        partition=json.loads((OUT/'partition'/ds/'RESULT.json').read_text())
        assert partition['status']=='complete' and partition['native_labels_identical']
        for method in METHODS:
            path=OUT/'runs'/ds/method
            result=json.loads((path/'RESULT.json').read_text());assert result['status']=='complete'
            assert result['centers_sha']==partition['centers_sha']
            assert result['labels_sha']==partition['labels_sha']
            assert len(result['builds'])==3;trials+=3
            for b in result['builds']:
                assert b['total_s']>0 and b['index_bytes']>0
                assert b['logical_rows']==(990448 if ds=='LAION' else 1000000)
                assert b['zero_rows']==(10 if ds=='GIST' else 0)
                if 'native_inventory' in b:
                    ptr=[v['pointer'] for v in b['native_inventory']]
                    assert len(ptr)==len(set(ptr))
                assert b['encode_s'] is None if method=='fp16' else b['encode_s']>0
            with (path/'RAW.csv').open() as f:raw=list(csv.DictReader(f))
            assert len(raw)==len(batches(ds))*len(TCS)*6
            keys=[(r['batch'],r['top_c'],r['direction'],r['group']) for r in raw]
            assert len(keys)==len(set(keys));groups+=len(raw)
            for p in result['points']:
                rr=[r for r in raw if int(r['batch'])==p['batch'] and int(r['top_c'])==p['top_c']]
                assert len(rr)==6
                mean=sum(float(r['seconds']) for r in rr)/6
                assert mean>0 and math.isclose(p['qps'],p['batch']/mean,rel_tol=1e-12)
                assert math.isclose(sum(float(r['recall']) for r in rr)/6,p['recall'],abs_tol=1e-14)
                points+=1
            route_diffs+=sum(r['different_query_sets'] for r in result['routing'])
    assert (trials,points,groups)==(36,260,1560)
    monitor=[json.loads(s) for s in (OUT/'GPU_MONITOR.jsonl').read_text().splitlines()]
    assert all(all(p['pid']==r['worker'] for p in r['processes']) for r in monitor)
    with (OUT/'POINTS.csv').open() as f:rows=list(csv.DictReader(f))
    with (OUT/'PARETO_POINTS.csv').open() as f:front=list(csv.DictReader(f))
    for p in front:
        assert p in rows
        same=[r for r in rows if all(r[k]==p[k] for k in ['dataset','method','batch'])]
        assert not any(float(r['recall'])>=float(p['recall']) and float(r['qps'])>=float(p['qps']) and (float(r['recall'])>float(p['recall']) or float(r['qps'])>float(p['qps'])) for r in same)
    with (OUT/'TARGET_QPS.csv').open() as f:targets=list(csv.DictReader(f))
    for t in targets:
        good=[r for r in rows if all(r[k]==t[k] for k in ['dataset','method','batch']) and float(r['recall'])>=float(t['threshold'])]
        if good:assert math.isclose(float(t['qps']),max(float(r['qps']) for r in good),rel_tol=1e-12)
        else:assert not t['qps']
    sources=json.loads((OUT/'SOURCES.json').read_text());assert all(file_sha(p)==h for p,h in sources.items())
    dump(OUT/'FINAL_AUDIT.json',dict(status='pass',formal_preparations=trials,aggregated_points=points,directional_group_means=groups,timed_calls=groups*3,
         same_partition_hashes_all_methods=True,raw_aggregation_verified=True,strict_pareto_verified=True,threshold_selection_verified=True,
         gpu_monitor_samples=len(monitor),sampled_foreign_gpu_processes=0,source_locks_unchanged=True,original_cuvs_and_production_unchanged=True,
         native_route_query_budget_set_differences=route_diffs,finished=time.time()))

if __name__=='__main__':main()
