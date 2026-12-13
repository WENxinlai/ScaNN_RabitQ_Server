"""Independent arithmetic, provenance, exclusive-GPU and delivery checks."""
import csv,json,math
import numpy as np
import pynvml
from .common import *
from .queue import snapshot

def main():
    assert protected()==json.loads((OUT/'PROTECTED_BEFORE.json').read_text())
    locked=json.loads((OUT/'SOURCE_LOCK.json').read_text());assert all(file_sha(HERE/k)==v for k,v in locked.items())
    for name in ['UNIT_TESTS.json','TRAINER_TESTS.json','MEMCHECK_TESTS.json','SYNCCHECK_TESTS.json']:
        assert json.loads((OUT/'setup'/name).read_text())['status']=='pass'
    for tool in ['memcheck','synccheck']:
        assert 'ERROR SUMMARY: 0 errors' in (OUT/'setup'/tool/'RUN.log').read_text()
    sanitizer={}
    for tool in ['memcheck','synccheck']:
        log=OUT/'setup'/tool/'RUN.log'
        sanitizer[tool]=dict(error_summary='0 errors',log_sha256=file_sha(log))
        (OUT/'setup'/f'{tool.upper()}_REPORT.txt').write_text(log.read_text())
    dump(OUT/'setup/SANITIZER_AUDIT.json',sanitizer)
    trace=json.loads((OUT/'OVERLAP_AUDIT.json').read_text());assert trace['status']=='pass'
    raw=list(csv.DictReader((OUT/'FORMAL_TRIALS.csv').open()));ss=list(csv.DictReader((OUT/'ABLATION.csv').open()));assert len(raw)==72 and len(ss)==24
    all_trials={};deltas=[];hashes={};source_hashes={};devices={}
    for name,ds,frac,v in jobs():
        dest=OUT/'runs'/name;result=json.loads((dest/'RESULT.json').read_text());assert result['status']=='complete'
        rr=json.loads((dest/'TRIALS.json').read_text());assert len(rr)==3;all_trials[name]=rr
        prov=json.loads((dest/'PROVENANCE.json').read_text());reference=json.loads((OLD/'runs'/f'{ds}_f{frac:g}_pytorch_fp32'/'TRIALS.json').read_text())
        assert prov['inputs']==json.loads((OLD/'runs'/f'{ds}_f{frac:g}_pytorch_fp32'/'PROVENANCE.json').read_text())['inputs']
        devices[name]=prov['gpu']
        if prov['gpu']!=GPU:assert prov['sources'][str((HERE/'dispatch.py').relative_to(ROOT))]==file_sha(HERE/'dispatch.py')
        assert prov['batch_size']==batch_size();hashes[ds]=prov['inputs']
        assert all(prov['sources'][str((HERE/k).relative_to(ROOT))]==sha for k,sha in locked.items())
        for i,(r,b) in enumerate(zip(rr,reference)):
            assert r['initial_ids_sha256']==b['initial_ids_sha256'] and len(r['metadata']['history'])==20
            assert r['csr_valid'] and r['center_norm_max_error']<1e-5 and r['assignment_sample_count']==2048
            assert 0<=r['recall10']<=1 and r['seconds']>0
            assert math.isclose(r['recall_delta_pp'],100*(r['recall10']-b['recall10']),abs_tol=1e-12)
            assert math.isclose(r['objective_delta'],r['objective_fp64']-b['objective_fp64'],abs_tol=1e-15)
            assert r['objective_pass']==(abs(r['objective_delta'])<=1e-3)
            assert r['recall_within_005pp']==(abs(r['recall_delta_pp'])<=.05+1e-10)
            if not r['objective_pass'] or not r['recall_within_005pp']:deltas.append(dict(dataset=ds,frac=frac,variant=v,trial=i,recall_delta_pp=r['recall_delta_pp'],objective_pass=r['objective_pass']))
            row=next(z for z in raw if z['dataset']==ds and float(z['frac'])==frac and z['variant']==v and int(z['trial'])==i)
            for k in ['seconds','objective_fp64','recall10','recall_delta_pp','assignment_fp64_max_excess','nvml_peak_mib','torch_peak_active_mib']:
                assert math.isfinite(float(row[k]))
            assert float(row['seconds'])==r['seconds'] and int(row['nvml_samples'])>0
            if frac==.5:assert r['fp32_async_available'] is False and r['fp32_async_recall_delta_pp'] is None
        ag=next(r for r in ss if (r['dataset'],float(r['frac']),r['variant'])==(ds,frac,v));times=[r['seconds'] for r in rr]
        assert math.isclose(float(ag['median_s']),np.median(times),rel_tol=1e-12)
        assert math.isclose(float(ag['std_s']),np.std(times,ddof=1),rel_tol=1e-12)
        source_hashes[str((dest/'TRIALS.json').relative_to(ROOT))]=file_sha(dest/'TRIALS.json')
    identical=[]
    for ds in TC:
        for frac in [1.,.5]:
            a=all_trials[f'{ds}_f{frac:g}_{VARIANTS[2]}'];b=all_trials[f'{ds}_f{frac:g}_{VARIANTS[3]}']
            same=all(x['centers_sha256']==y['centers_sha256'] and x['labels_sha256']==y['labels_sha256'] for x,y in zip(a,b))
            assert same,'Full single/dual partitions differ; investigate before delivery'
            identical.append(dict(dataset=ds,frac=frac,three_trials_identical=same))
    monitoring=[json.loads(s) for s in (OUT/'GPU_MONITOR.jsonl').read_text().splitlines()]
    assert monitoring and all(not r['foreign'] for r in monitoring)
    for p in (OUT/'setup').glob('*/GPU_MONITOR.jsonl'):
        assert all(not json.loads(s)['foreign'] for s in p.read_text().splitlines())
    pynvml.nvmlInit();owned={p for r in monitoring for p in r['pids']};release={}
    for gpu in sorted(set(devices.values())):
        h=pynvml.nvmlDeviceGetHandleByUUID(gpu);pids,mem,util=snapshot(h)
        assert not owned.intersection(pids)
        release[gpu]=dict(remaining_other_pids=pids,memory_mib=mem/2**20,own_gpu_processes_released=True)
    for ds in TC:
        for frac in [1.,.5]:assert len({devices[f'{ds}_f{frac:g}_{v}'] for v in VARIANTS})==1
    for name in ['P3B_ABLATION_BREAKDOWN.png','P3B_BUILD_TIME_COMPARISON.png']:assert (OUT/name).stat().st_size>1000
    z=dict(status='pass',configurations=24,formal_builds=72,warmups=48,separate_profiles=24,
        protected_unchanged=True,no_nan=True,statistics_verified=True,gpu_released=True,device_release=release,devices_by_job=devices,
        gpu_monitor_samples=len(monitoring),objective_gate=all(r['objective_pass'] for rr in all_trials.values() for r in rr),
        recall_005pp_is_reference_only=True,reference_exceedances=deltas,input_sha256=hashes,
        single_dual_complete_partition_checks=identical,source_lock=locked,delivery_sources=sources(),raw_sources=source_hashes,
        safety_evidence='CUDA edge/stream/trajectory tests + memcheck/synccheck zero errors + same complete b2/b3 partitions + explicit slot events and joins',
        batch_lock_sha256=file_sha(OUT/'BATCH_LOCK.json'))
    dump(OUT/'AUDIT.json',z);print('Audit passed; objective gate',z['objective_gate'],'Recall reference exceedances',len(deltas))
if __name__=='__main__':main()
