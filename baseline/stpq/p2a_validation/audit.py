"""CPU-only delivery checks independent of report aggregation."""
import csv
import json
import math
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
from .common import *
from .allocator import resident,solve
from baseline.stpq.equal_bit_p06 import common as p06

def main():
    a=json.loads((OUT/'AUDIT.json').read_text());assert a['status']=='pass'
    lock=OUT/'allocator/SELECTION_LOCK.json';assert file_sha(lock)==a['selection_lock_sha256']==lock.with_suffix('.sha256').read_text().strip()
    selection=json.loads(lock.read_text());spec=json.loads((OUT/'SPECTRA_ONLY.json').read_text());c={int(k):v for k,v in selection['constants'].items()}
    assert selection['default_eta']==.70 and not selection['query_or_gt_access']
    assert selection['blocked_access_test']==['/home/lwx/.cache/forbidden_query.npy']
    assert all(r['writing'] or r['path']==str(OUT/'SPECTRA_ONLY.json') for r in selection['opened_files'])
    for r in selection['selections']:
        meta=spec[r['dataset']];check=solve(meta,c,r['eta'])
        assert all(check[k]==v for k,v in r.items() if k not in ('dataset','default','solve_ms'))
        if r['status']=='selected':
            cfg=p06.make(r['mode'],r['dims'],r['bits'],beta_bits=32)
            _,inv=p06.inventory(r['dataset'],cfg)
            assert inv['resident_bytes']==r['resident_bytes']==resident(meta,r['dims'],r['bits'])<=meta['cap_bytes']
    summaries=list(csv.DictReader((OUT/'INTERLEAVED_MAIN_BENCH.csv').open()));assert len(summaries)==9
    days=set();counts=0
    expected=['v3','rabitq_individual','fp16','fp16','rabitq_individual','v3']*3
    for ds in DATASETS:
        path=OUT/'interleaved'/ds/'RAW.csv';raw=list(csv.DictReader(path.open()));assert [r['method'] for r in raw]==expected
        assert len({r['pid'] for r in raw})==1
        for r in raw:
            days.add(datetime.fromisoformat(r['started_utc']).astimezone(ZoneInfo('Asia/Taipei')).date().isoformat())
            assert int(r['calls'])==3 and int(r['warmups'])==2
        counts+=sum(int(r['calls']) for r in raw)
        for row in [r for r in summaries if r['dataset']==ds]:
            rr=[r for r in raw if r['method']==row['method']];assert len(rr)==6
            med=float(np.median([float(r['seconds']) for r in rr]));assert math.isclose(int(row['batch'])/med,float(row['qps']),rel_tol=1e-12)
            times=[float(v['seconds']) for v in rr]
            assert float(row['group_seconds_min'])==min(times) and float(row['group_seconds_max'])==max(times)
            for direction in ('forward','reverse'):
                dm=float(np.median([float(v['seconds']) for v in rr if v['direction']==direction]))
                assert dm==float(row[direction+'_seconds_median'])
            assert abs(float(np.mean([float(r['recall']) for r in rr]))-float(row['recall']))<1e-12
            assert float(row['resident_change_mib'])==0 and file_sha(path)==row['raw_sha256']
            ours=next(r for r in summaries if r['dataset']==ds and r['method']=='v3')
            assert math.isclose(float(ours['qps'])/float(row['qps']),float(row['v3_speedup']),rel_tol=1e-12)
        offline=json.loads((OUT/'offline'/ds/'COMPLETE.json').read_text());assert offline['status']=='pass' and offline['selection_lock_sha256']==file_sha(lock)
        # Verify SSE -> RMSE for newly evaluated configurations.
        for result in (OUT/'offline'/ds/'restored'/ds/'configs').glob('*/RESULT.json'):
            value=json.loads(result.read_text());blocks=list(csv.DictReader((result.parent/'ERROR_BLOCKS.csv').open()))
            for kind in ('random','neighbor'):
                rr=[r for r in blocks if r['pair_kind']==kind]
                rmse=math.sqrt(sum(float(r['squared_error_sum']) for r in rr)/sum(int(r['count']) for r in rr))
                assert math.isclose(rmse,value[kind+'_rmse'],rel_tol=1e-12)
    assert len(days)==1 and counts==162
    assert len({j['gpu'] for j in a['jobs']})==1 and len(a['jobs'])==6
    samples=[json.loads(s) for s in (OUT/'GPU_MONITOR.jsonl').read_text().splitlines()]
    assert all(all(p['pid']==r['worker_pid'] for p in r['processes']) for r in samples)
    assert protected()==a['protected_before'] and sources()==a['source_hashes']
    for name,sha in a['output_hashes'].items():assert file_sha(OUT/name)==sha,name
    return dict(status='pass',spectra_only_input_guard_verified=True,allocator_no_reselection=True,all_nine_selections_replayed=True,
        storage_model_matches_prior_inventory=True,raw_interleaving_and_medians_verified=True,raw_groups=54,timed_calls=162,
        one_gpu=a['gpu'],same_local_dates=sorted(days),exclusive_monitor_samples=len(samples),protected_unchanged=True)
if __name__=='__main__':print(main())
