"""Independent artifact/source/resource audit; quality failures are not hidden."""
import csv
import json
import math
import numpy as np
import pynvml
from .common import *
from .queue import snapshot


def main():
    before=json.loads((OUT/'PROTECTED_BEFORE.json').read_text());assert protected()==before
    locked=json.loads((OUT/'SOURCE_LOCK.json').read_text());assert all(file_sha(HERE/n)==sha for n,sha in locked.items())
    for name in ['UNIT_TESTS.json','TRAINER_TESTS.json']:assert json.loads((OUT/'setup'/name).read_text())['status']=='pass'
    rows=list(csv.DictReader((OUT/'FORMAL_TRIALS.csv').open()));summary=list(csv.DictReader((OUT/'ABLATION.csv').open()))
    assert len(rows)==81 and len(summary)==27
    initials={};inputs={};quality_failures=[];source_records={}
    numeric=['seconds','objective_fp64','recall10','assignment_fp64_max_excess','objective_delta','recall_delta_pp','torch_peak_active_mib','nvml_process_peak_mib']
    for name,ds,frac,variant in jobs():
        dest=OUT/'runs'/name;result=json.loads((dest/'RESULT.json').read_text());assert result['status']=='complete'
        trials=json.loads((dest/'TRIALS.json').read_text());assert len(trials)==3
        prov=json.loads((dest/'PROVENANCE.json').read_text())
        for n,sha in locked.items():assert prov['sources'][str((HERE/n).relative_to(ROOT))]==sha
        if ds in inputs:assert inputs[ds]==prov['inputs']
        inputs[ds]=prov['inputs']
        for t,r in enumerate(trials):
            assert r['trial']==t and len(r['metadata']['history'])==20
            for key in numeric:
                if key in r:assert math.isfinite(r[key]),(name,key)
            assert r['seconds']>0 and 0<=r['recall10']<=1 and r['csr_valid']
            assert r['assignment_sample_count']==2048 and r['center_norm_max_error']<1e-5
            if ds in initials:assert initials[ds]==r['initial_ids_sha256']
            initials[ds]=r['initial_ids_sha256']
            match=next(v for v in rows if v['dataset']==ds and float(v['frac'])==frac and v['variant']==variant and int(v['trial'])==t)
            for key in numeric:assert math.isfinite(float(match[key])),(name,key)
            assert float(match['seconds'])==r['seconds'] and int(match['nvml_samples'])>0
            if variant!='pytorch_fp32':
                baseline=json.loads((OUT/'runs'/f'{ds}_f{frac:g}_pytorch_fp32'/'TRIALS.json').read_text())[t]
                assert math.isclose(r['objective_delta'],r['objective_fp64']-baseline['objective_fp64'],abs_tol=1e-15)
                assert math.isclose(r['recall_delta_pp'],(r['recall10']-baseline['recall10'])*100,abs_tol=1e-12)
            expected=abs(r['objective_delta'])<=1e-3 and abs(r['recall_delta_pp'])<=.05+1e-10
            assert r['quality_pass']==expected
            if variant=='v3_full_cuda' and not expected:quality_failures.append({k:r[k] for k in ['dataset','frac','trial','objective_delta','recall_delta_pp']})
        ag=next(v for v in summary if v['dataset']==ds and float(v['frac'])==frac and v['variant']==variant)
        tt=[r['seconds'] for r in trials]
        assert math.isclose(float(ag['median_s']),np.median(tt),rel_tol=1e-12)
        assert math.isclose(float(ag['std_s']),np.std(tt,ddof=1),rel_tol=1e-12)
        source_records[str((dest/'TRIALS.json').relative_to(ROOT))]=file_sha(dest/'TRIALS.json')
    for row in csv.DictReader((OUT/'BASELINE_COMPARISON.csv').open()):
        if row.get('source_file'):assert file_sha(ROOT/row['source_file'])==row['source_sha256']
    monitoring=[json.loads(line) for line in (OUT/'GPU_MONITOR.jsonl').read_text().splitlines()]
    assert monitoring and all(not row['foreign'] for row in monitoring)
    pynvml.nvmlInit();handle=pynvml.nvmlDeviceGetHandleByUUID(GPU);pids,mem,util=snapshot(handle)
    owned={pid for row in monitoring for pid in row['pids']};assert not set(pids)&owned
    result=dict(status='pass',quality_gate='pass' if not quality_failures else 'fail',quality_failures=quality_failures,
        configurations=27,formal_builds=81,warmup_builds=54,separate_profile_builds=27,protected_files=len(before),protected_unchanged=True,
        no_nan=True,raw_medians_and_sample_std_verified=True,input_sha256=inputs,initial_centers_sha256=initials,
        measured_source_lock=locked,delivery_sources=sources(),raw_sha256=source_records,gpu=GPU,gpu_released=True,
        gpu_memory_mib=mem/2**20,remaining_foreign_pids=pids,gpu_monitor_samples=len(monitoring))
    dump(OUT/'AUDIT.json',result)
    print(json.dumps({k:v for k,v in result.items() if k not in ['measured_source_lock','delivery_sources','raw_sha256','input_sha256','initial_centers_sha256']},indent=2))


if __name__=='__main__':main()
