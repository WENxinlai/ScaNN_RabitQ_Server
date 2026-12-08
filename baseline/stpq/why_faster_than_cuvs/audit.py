"""Independent completeness, provenance and aggregation audit after the queue."""
import math
import numpy as np
from .common import *

def main():
    lock=json.loads((OUT/'SOURCE_LOCK.json').read_text())
    assert all(file_sha(p)==h for p,h in lock['hashes'].items()),'locked source changed'
    assert file_sha(PART_CACHE/'libfixed.so')==lock['binary_sha']
    original=json.loads((PREV/'setup/BUILD.json').read_text())['changes']
    for rel,row in original.items():assert file_sha(ROOT/'cuvs_rabitq/cpp/src/neighbors'/rel)==row['original_sha']
    for ds in CONFIG:assert verify_partition(ds)[1]==lock['partitions'][ds]
    smoke=json.loads((OUT/'setup/CORRECTNESS.json').read_text());assert smoke['status']=='pass' and len(smoke['checks'])==36
    expected=set()
    for ds in CONFIG:
        for m in METHODS:
            if ds!='GIST' and m!='unfused':
                expected.update(('E1',ds,m,b,FIXED[ds],32) for b in BATCHES)
            if m!='rabitq_fast':expected.update(('E2',ds,m,1000 if ds=='GIST' else 10000,tc,32) for tc in TCS)
        if ds!='GIST':expected.update(('E3',ds,'ours',10000,FIXED[ds],qt) for qt in (16,32))
    observed=set();allpoints=[];rawgroups=0;stagerows=0;pipeline=0
    for ds in CONFIG:
        for m in METHODS:
            if ds=='GIST' and m=='rabitq_fast':continue
            dest=OUT/'runs'/ds/m;z=json.loads((dest/'RESULT.json').read_text());assert z['status']=='complete';pipeline+=1
            for key in ('centers_sha','labels_sha'):assert z[key]==lock['partitions'][ds][key]
            with (dest/'RAW.csv').open() as f:raw=list(csv.DictReader(f))
            keys=[(r['experiment'],int(r['batch']),int(r['top_c']),int(r['qt']),r['direction'],int(r['group'])) for r in raw]
            assert len(keys)==len(set(keys));rawgroups+=len(raw)
            for p in z['points']:
                key=(p['experiment'],ds,m,p['batch'],p['top_c'],p['qt']);assert key not in observed;observed.add(key)
                rr=[r for r in raw if (r['experiment'],int(r['batch']),int(r['top_c']),int(r['qt']))==(key[0],key[3],key[4],key[5])]
                assert len(rr)==6 and {r['direction'] for r in rr}=={'forward','reverse'} and all(int(r['calls'])==3 for r in rr)
                sec=sum(float(r['seconds']) for r in rr)/6;rec=sum(float(r['recall']) for r in rr)/6
                assert sec>0 and math.isclose(p['qps'],p['batch']/sec,rel_tol=1e-12)
                assert math.isclose(p['recall'],rec,abs_tol=1e-14)
                allpoints.append(p)
            assert all(s['milliseconds']>=0 for s in z['stages']);stagerows+=len(z['stages'])
            for s in z['sharing']:
                assert 1<=s['mean_queries_per_active_block']<=s['block_query_capacity']
                assert s['query_cluster_pairs']==s['batch']*s['top_c']
            if m in ('ours','unfused'):assert len(z['paired_checks'])==3
    assert observed==expected and len(observed)==208 and rawgroups==1248 and pipeline==14
    with (OUT/'STEP_TARGETS.csv').open() as f:targets=list(csv.DictReader(f))
    assert len(targets)==12
    for t in targets:
        ds=t['dataset'];m=next(k for k,v in NAMES.items() if v==t['method'])
        best=target([p for p in allpoints if p['dataset']==ds and p['method']==m and p['experiment']=='E2'],ds)
        assert int(t['top_c'])==best['top_c'] and math.isclose(float(t['qps']),best['qps'],rel_tol=1e-12)
    profs=0
    for ds in CONFIG:
        for m in ('ours','rabitq_individual'):
            dest=OUT/'profiles'/ds/m
            p=json.loads((dest/'RESULT.json').read_text());w=json.loads((dest/'WORKER.json').read_text());mm=json.loads((dest/'MEMORY_MODEL.json').read_text())
            assert p['status']=='complete' and w['status']=='complete' and p['profiled_queries']==3
            assert file_sha(p['rep_file'])==p['rep_sha']
            assert file_sha(Path(p['rep_file']).with_suffix('.sqlite'))==p['sqlite_sha']
            assert all(mm[k] is None for k in ('dram_read_bytes','l2_hit_rate','tensor_core_activity'))
            assert 0<mm['modeled_read_lower_bytes']<=mm['modeled_read_upper_bytes']
            with (dest/'KERNELS.csv').open() as f:ks=list(csv.DictReader(f))
            assert sum(int(r['launches']) for r in ks)==p['total_kernel_launches']
            assert abs(sum(float(r['time_share_pct']) for r in ks)-100)<1e-9
            names=['head_scan','fused_rank'] if m=='ours' else ['computeInnerProductsWithLUT16OptBlockSort']
            for name in names:assert sum(int(r['launches']) for r in ks if name in r['kernel'])==3,(ds,m,name)
            best=target([t for t in allpoints if t['experiment']=='E2' and t['dataset']==ds and t['method']==m],ds)
            assert w['top_c']==best['top_c'] and mm['top_c']==w['top_c']
            with (dest/'KERNEL_PHASES_RAW.csv').open() as f:phase_rows=list(csv.DictReader(f))
            assert {r['query'] for r in phase_rows}=={'formal_query_0','formal_query_1','formal_query_2'}
            assert sum(int(r['launches']) for r in phase_rows)==p['total_kernel_launches']
            assert math.isclose(sum(int(r['total_ns']) for r in phase_rows)/3e6,p['gpu_kernel_sum_ms_per_query'],rel_tol=1e-12)
            profs+=1
    with (OUT/'KERNEL_LAUNCH_GEOMETRY.csv').open() as f:geometry=list(csv.DictReader(f))
    assert len(geometry)==9
    for row in geometry:
        ds=row['dataset'];m=next(k for k,v in NAMES.items() if v==row['method'])
        pp=target([p for p in allpoints if p['dataset']==ds and p['method']==m and p['experiment']=='E2'],ds)
        if 'head_scan' in row['kernel']:
            assert int(row['grid_blocks'])==pp['batch']*pp['top_c']//32+2000 and int(row['threads_per_block'])==64
        elif 'computeInnerProducts' in row['kernel']:
            assert int(row['grid_blocks'])==pp['batch']*pp['top_c'] and int(row['threads_per_block'])==256
        assert int(row['launches'])==3
    monitor=[json.loads(s) for s in (OUT/'GPU_MONITOR.jsonl').read_text().splitlines()]
    assert not any(r['foreign'] for r in monitor)
    sources=json.loads((OUT/'SOURCES.json').read_text());assert all(file_sha(p)==h for p,h in sources.items())
    assert len(list(OUT.glob('*.png')))==8 and not list(OUT.rglob('*.pdf'))
    dump(OUT/'FINAL_AUDIT.json',dict(status='pass',query_pipelines=pipeline,measured_points=len(observed),directional_group_means=rawgroups,timed_calls=rawgroups*3,correctness_cases=36,nsys_profiles=profs,nsys_queries=18,stage_event_rows=stagerows,
        source_partition_binary_hashes_verified=True,original_production_cuvs_unchanged=True,raw_aggregation_verified=True,threshold_selection_verified=True,nsys_counts_and_shares_verified=True,hardware_counters_not_fabricated=True,gpu_samples=len(monitor),foreign_gpu_process_samples=0,
        report_source_sha=file_sha(HERE/'report.py'),audit_source_sha=file_sha(HERE/'audit.py')))
    print((OUT/'FINAL_AUDIT.json').read_text())

if __name__=='__main__':main()
