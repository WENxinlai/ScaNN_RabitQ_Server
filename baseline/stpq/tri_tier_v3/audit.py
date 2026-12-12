"""Independent post-run checks; no GPU work or new timings."""
import csv
import json
import math
import numpy as np
from .common import *

def main():
    a=json.loads((OUT/'AUDIT.json').read_text());assert a['status']=='pass'
    points=list(csv.DictReader((OUT/'BENCH_RESULTS.csv').open()));assert len(points)==104
    for row in points:
        path=ROOT/row['raw_source'];assert file_sha(path)==row['raw_sha256']
        raw=list(csv.DictReader(path.open()));selected=[r for r in raw if int(r['batch'])==int(row['batch']) and int(r['top_c'])==int(row['top_c'])]
        assert len(selected)==6
        med=float(np.median([float(r['seconds']) for r in selected]));assert med>0
        assert math.isclose(int(row['batch'])/med,float(row['qps']),rel_tol=1e-12)
        assert math.isclose(float(np.mean([float(r['recall']) for r in selected])),float(row['recall']),abs_tol=1e-12)
    front=list(csv.DictReader((OUT/'PARETO_POINTS.csv').open()))
    key=lambda r:(r['dataset'],r['method'],int(r['top_c']))
    expected=[]
    for r in points:
        dominated=any(v['dataset']==r['dataset'] and v['method']==r['method'] and float(v['recall'])>=float(r['recall']) and float(v['qps'])>=float(r['qps']) and
            (float(v['recall'])>float(r['recall']) or float(v['qps'])>float(r['qps'])) for v in points)
        if not dominated:expected.append(r)
    assert {key(r) for r in front}=={key(r) for r in expected}
    stage=list(csv.DictReader((OUT/'STAGE_BREAKDOWN.csv').open()));assert len(stage)==20
    for r in stage:
        raw=list(csv.DictReader((OUT/r['dataset']/'STAGE_RAW.csv').open()))
        rr=[float(v['milliseconds']) for v in raw if v['stage']==r['stage'] and v['beta_head_enabled']==r['beta_head_enabled']];assert len(rr)==9
        assert float(np.median(rr))==float(r['milliseconds_median'])
    for ds in DATASETS:
        index=json.loads((OUT/ds/'INDEX_AUDIT.json').read_text());cc=json.loads((OUT/ds/'CORRECTNESS.json').read_text())
        assert sum(index['tensor_bytes'].values())==index['resident_bytes']==sum(cc['selected_resident_tensor_bytes'].values())
        assert index['resident_mib']<=index['native_resident_mib']
        selected=cc['modes'][cc['selected_mode']];assert abs(selected['delta_vs_offline_pp'])<=.02
        assert len({m['candidates_sha256'] for m in cc['modes']})==1
        if cc['selected_mode']!=0:assert not cc['modes'][0]['within_002pp'] and cc['selected_mode']==2
        actual=next(r for r in points if r['dataset']==ds and r['method']=='v3' and int(r['top_c'])==CONFIG[ds][3])
        assert abs(float(actual['recall'])-selected['recall10'])<1e-12
        assert json.loads((OUT/'restored'/ds/'INPUTS.json').read_text())==json.loads((p06b.OUT/ds/'INPUTS.json').read_text())
    monitor=[json.loads(s) for s in (OUT/'GPU_MONITOR.jsonl').read_text().splitlines()]
    assert monitor and all(all(p['pid']==r['worker_pid'] for p in r['processes']) for r in monitor)
    assert protected()==a['protected_before']
    binaries={str(p.relative_to(ROOT)):file_sha(p) for p in (CACHE/'extensions').rglob('*.so')}
    assert any('stpq_tri_tier_v3' in p for p in binaries)
    return dict(status='pass',new_points=26,all_points=104,new_timed_calls=468,raw_medians_verified=True,
        stage_medians_verified=True,strict_pareto_verified=True,actual_storage_verified=True,full_query_precision_gates_passed=True,
        protected_unchanged=True,exclusive_gpu_samples=len(monitor),jit_binary_hashes=binaries)

if __name__=='__main__':print(main())
