"""Independent delivery checks; no GPU evaluation or historical writes."""
import csv
import json
import math
from collections import Counter,defaultdict
import numpy as np
from .common import *
from .queue import jobs,occupancy
from .worker import grid

def main():
    from .archive_audit import main as audit_archive
    archive_audit=audit_archive()
    before=json.loads((OUT/'PROTECTED_BEFORE.json').read_text());after=protected()
    assert before==after,'Protected historical source/results changed'
    count=0;skiprows=[];raw_hashes={}
    for name,args in jobs():
        dest=OUT/'runs'/name;status=json.loads((dest/'RESULT.json').read_text());assert status['status']=='complete'
        ds,method=args[:2];part='cuvs' if '--partition' in args else 'spherical';k=int(args[-1]) if '--clusters' in args else 0
        expected=grid(ds,method,part,k);skips=status['skips'];skiprows.extend([dict(job=name,**v) for v in skips])
        p=dest/'RAW.csv';raw=list(csv.DictReader(p.open())) if p.exists() else []
        assert len(raw)==(2*len(expected)-len(skips))*5==status['raw_observations'];count+=len(raw)
        raw_hashes[str(p.relative_to(ROOT))]=file_sha(p) if p.exists() else None
        groups=defaultdict(list)
        for row in raw:
            for key in ['seconds','qps','duplicate_recall','f1','agreement']:
                assert math.isfinite(float(row[key])),(name,key)
            assert float(row['seconds'])>0 and float(row['qps'])>0 and int(row['fp'])==0
            assert int(row['tp'])+int(row['fp'])+int(row['tn'])+int(row['fn'])==int(row['batch'])
            assert 0<=float(row['duplicate_recall'])<=1
            groups[row['configuration']].append(row)
        assert all(len(rr)==10 for rr in groups.values())
        b=json.loads((dest/'BUILD.json').read_text())
        if method=='ours':
            assert sum(b['tensor_bytes'].values())==b['index_resident_bytes']
            assert b['index_resident_mib']<=CAP[ds]
            assert b['resident_gpu_bytes']==b['index_resident_bytes']+b['exact_base_bytes']
            assert json.loads((dest/'CORRECTNESS.json').read_text())['status']=='pass'
            if part=='cuvs':assert b['partition_metadata']['native_default_fit_predict'] and b['partition_metadata']['assignment_fp64_max_excess']<1e-5
        if method=='semhash':assert file_sha(b['graph_file'])==b['graph_file_sha256'] and b['same_graph_for_all_query_grids']
    points=list(csv.DictReader((OUT/'POINTS.csv').open()));front=list(csv.DictReader((OUT/'PARETO_POINTS.csv').open()))
    groups=defaultdict(list)
    for row in points:
        assert row['source'] in ['archived','measured'] and file_sha(ROOT/row['source_file'])==row['source_sha256']
        assert 0<=float(row['duplicate_recall'])<=1 and math.isfinite(float(row['qps'])) and float(row['qps'])>0
        if row['source']=='measured':
            rr=[r for r in csv.DictReader((ROOT/row['source_file']).open()) if r['configuration']==row['configuration']]
            assert len(rr)==10 and math.isclose(float(row['qps']),int(row['batch'])/np.median([float(r['seconds']) for r in rr]),rel_tol=1e-12)
        if row['method']=='ours' and row['partition']=='cuvs':continue
        groups[(row['dataset'],row['batch'],row['tau'],row['method'])].append(row)
    fgroups=defaultdict(list)
    for row in front:fgroups[(row['dataset'],row['batch'],row['tau'],row['method'])].append(row)
    for key,rows in groups.items():
        expected={(float(r['duplicate_recall']),float(r['qps'])) for r in rows if not any(float(v['duplicate_recall'])>=float(r['duplicate_recall']) and float(v['qps'])>=float(r['qps']) and (float(v['duplicate_recall'])>float(r['duplicate_recall']) or float(v['qps'])>float(r['qps'])) for v in rows)}
        observed=[(float(r['duplicate_recall']),float(r['qps'])) for r in fgroups[key]]
        assert set(observed)==expected and len(observed)==len(expected)
        assert all(a[0]<b[0] and a[1]>b[1] for a,b in zip(observed,observed[1:]))
    monitoring=[json.loads(s) for s in (OUT/'GPU_MONITOR.jsonl').read_text().splitlines()]
    completed_pids={name:json.loads((OUT/'runs'/name/'PROVENANCE.json').read_text())['pid'] for name,_ in jobs()}
    aborted=[]
    for recovery in (OUT/'attempts').glob('*/RECOVERY.json'):
        evidence=json.loads(recovery.read_text())
        if evidence.get('reason') in ['foreign_gpu_during_build','historical_partition_hash_gate_before_timing']:
            assert evidence['formal_observations']==0
            assert not (recovery.parent/'RAW.csv').exists()
            provenance=json.loads((recovery.parent/'PROVENANCE.json').read_text())
            assert provenance['pid']==evidence['worker_pid']
            aborted.append(evidence)
    aborted_keys={(r['job'],r['worker_pid']) for r in aborted}
    gpu_rows=[r for r in monitoring if not r['job'].endswith('_semhash')]
    gpu_monitoring=[r for r in gpu_rows if r['worker_pid']==completed_pids[r['job']]]
    interrupted=[r for r in gpu_rows if r['worker_pid']!=completed_pids[r['job']]]
    assert all((r['job'],r['worker_pid']) in aborted_keys for r in interrupted),'Unaccounted interrupted GPU attempt'
    assert gpu_monitoring and all(not r['foreign'] for r in gpu_monitoring)
    hardware=list(csv.DictReader((OUT/'setup/GPU_HARDWARE.csv').open()))
    device=next(r for r in hardware if r[' uuid'].strip()==GPU)
    assert 'V100' in device[' name']
    pids,mem,util=occupancy()
    owned={pid for row in gpu_monitoring for pid in row['pids']}
    assert not (set(pids)&owned),'An experiment GPU process remains after completion'
    result=dict(status='pass',raw_formal_calls=count,aggregated_points=len(points),strict_pareto_points=len(front),
        protected_files=len(before),protected_unchanged=True,source_sha256=sources(),raw_sha256=raw_hashes,
        no_nan_or_out_of_bounds=True,strict_pareto_verified=True,raw_medians_verified=True,archive_audit=archive_audit,
        gpu_released=True,gpu=GPU,gpu_model=device[' name'].strip(),gpu_memory_mib=mem,post_completion_foreign_pids=pids,gpu_monitor_samples=len(gpu_monitoring),cpu_job_monitor_samples=len(monitoring)-len(gpu_rows),interrupted_build_monitor_samples=len(interrupted),interrupted_builds=aborted,skips=skiprows,
        protocol_sha256=file_sha(HERE/'PROTOCOL.md'),threshold_audit=json.loads((OUT/'preflight/AUDIT.json').read_text()))
    dump(OUT/'AUDIT.json',result);print(json.dumps({k:v for k,v in result.items() if k not in ['source_sha256','raw_sha256','threshold_audit']},indent=2))

if __name__=='__main__':main()
