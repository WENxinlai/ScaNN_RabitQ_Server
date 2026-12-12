"""CPU-only delivery audit independently checking raw aggregation and provenance."""
import csv
import json
import math
import numpy as np
from .common import *

def main():
    a=json.loads((OUT/'AUDIT.json').read_text());assert a['status']=='pass'
    points=list(csv.DictReader((OUT/'BENCH_RESULTS.csv').open()));assert len(points)==53
    for r in points:
        path=ROOT/r['raw_source'];assert file_sha(path)==r['raw_sha256']
        raw=list(csv.DictReader(path.open()))
        rr=[v for v in raw if int(v['batch'])==10000 and int(v['top_c'])==int(r['top_c']) and (r['origin']!='current_run' or v['R']==r['R'])];assert len(rr)==6
        assert math.isclose(10000/np.median([float(v['seconds']) for v in rr]),float(r['qps']),rel_tol=1e-12)
        assert abs(np.mean([float(v['recall']) for v in rr])-float(r['recall']))<1e-12
    mainpoints=[r for r in points if not (r['method']=='v3' and r['R']=='128')]
    front=list(csv.DictReader((OUT/'PARETO_POINTS.csv').open()));expected=[]
    for r in mainpoints:
        dominated=any(v['method']==r['method'] and float(v['recall'])>=float(r['recall']) and float(v['qps'])>=float(r['qps']) and (float(v['recall'])>float(r['recall']) or float(v['qps'])>float(r['qps'])) for v in mainpoints)
        if not dominated:expected.append(r)
    key=lambda r:(r['method'],r['top_c']);assert {key(r) for r in front}=={key(r) for r in expected}
    stage=list(csv.DictReader((OUT/'STAGE_BREAKDOWN.csv').open()));assert len(stage)==10
    raw=list(csv.DictReader((OUT/'LAION/STAGE_RAW.csv').open()))
    for r in stage:
        rr=[float(v['milliseconds']) for v in raw if v['stage']==r['stage'] and v['beta_head_enabled']==r['beta_head_enabled']];assert len(rr)==9 and float(np.median(rr))==float(r['milliseconds_median'])
    idx=json.loads((OUT/'LAION/INDEX_AUDIT.json').read_text());cc=json.loads((OUT/'LAION/CORRECTNESS.json').read_text())
    assert sum(idx['tensor_bytes'].values())==idx['resident_bytes']==540002500==sum(cc['selected_resident_tensor_bytes'].values())
    assert 'head' not in idx['tensor_bytes'] and idx['resident_mib']<=idx['native_resident_mib']
    selected=cc['modes'][cc['selected_mode']];assert abs(selected['delta_vs_offline_pp'])<=.02
    assert len({r['candidates_sha256'] for r in cc['modes']})==1
    if cc['selected_mode']!=0:assert not cc['modes'][0]['within_002pp'] and cc['selected_mode']==2
    assert json.loads((OUT/'restored/LAION/INPUTS.json').read_text())==json.loads((p06b.OUT/'LAION/INPUTS.json').read_text())
    assert json.loads((OUT/'UNIT_TESTS.json').read_text())['status']=='pass'
    assert json.loads((OUT/'LAION/UNPACK_AUDIT.json').read_text())['stage1_scores_and_ids_bitwise_equal']
    monitor=[json.loads(s) for s in (OUT/'GPU_MONITOR.jsonl').read_text().splitlines()]
    assert monitor and all(all(p['pid']==r['worker_pid'] for p in r['processes']) for r in monitor)
    assert protected()==a['protected_before'] and sources()==a['source_hashes']
    binaries={str(p.relative_to(ROOT)):file_sha(p) for p in (CACHE/'extensions').rglob('*.so')};assert any('stpq_decoupled_sc_v3' in p for p in binaries)
    return dict(status='pass',new_points=14,all_points=53,new_timed_calls=252,raw_medians_verified=True,
        stage_medians_verified=True,strict_pareto_verified=True,actual_storage_verified=True,full_query_precision_gates_passed=True,
        protected_unchanged=True,exclusive_gpu_samples=len(monitor),jit_binary_hashes=binaries)
if __name__=='__main__':print(main())
