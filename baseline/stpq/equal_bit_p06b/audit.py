"""Post-run independent raw-SSE, integer-hit and protected-file verification."""
import csv
import json
import math
from .common import *

def main():
    a=json.loads((OUT/'AUDIT.json').read_text());assert a['status']=='pass'
    quality_count=0;raw_rows=[]
    for ds in DATASETS:
        for cfg in select(ds):
            qcfg=prior.variant(ds,cfg,'p06b_beta16',beta_bits=16)
            path=OUT/ds/'configs'/qcfg['config_id'];quality=json.loads((path/'RESULT.json').read_text())
            blocks=list(csv.DictReader((path/'ERROR_BLOCKS.csv').open()))
            for kind in ('random','neighbor'):
                bb=[r for r in blocks if r['pair_kind']==kind];n=sum(int(r['count']) for r in bb)
                assert n==(100000 if kind=='random' or ds=='GIST' else 1000000)
                rmse=math.sqrt(sum(float(r['squared_error_sum']) for r in bb)/n)
                assert math.isclose(rmse,quality[kind+'_rmse'],rel_tol=1e-12)
            inv=list(csv.DictReader((OUT/ds/'selected'/cfg['config_id']/'INVENTORY.csv').open()))
            assert sum(int(r['bytes']) for r in inv)==cfg['resident_bytes']
            assert sum(int(r['bytes']) for r in inv if r['name'].startswith('beta_'))==4*(NS[ds]-(10 if ds=='GIST' else 0))
            for record in (OUT/ds/'selected'/cfg['config_id']).glob('beta*_R*_K*.json'):
                r=json.loads(record.read_text());raw_rows.append(r)
                assert r['neighbor_rmse']==quality['neighbor_rmse']
                assert r['neighbor_rmse_ratio_vs_rabitq']==quality['neighbor_rmse_ratio_vs_rabitq']
                assert r['final_recall10']==r['final_gt_hits']/r['gt_denominator']
                assert r['stage1_recall10_in_R']==r['stage1_gt_hits']/r['gt_denominator']
            quality_count+=1
    assert quality_count==8 and len(raw_rows)==60
    # Verify aggregate CSV against every original point, not just its row count.
    aggregate=list(csv.DictReader((OUT/'RECALL_RESULTS.csv').open()));assert len(aggregate)==60
    key=lambda r:(r['dataset'],r['config_id'],str(r['beta_head_enabled']),int(r['R']),int(r['local_k']))
    index={key(r):r for r in raw_rows};assert len(index)==60
    for r in aggregate:
        original=index[key(r)]
        for name in ('resident_bytes','neighbor_rmse','stage1_gt_hits','final_gt_hits','delta_recall_pp','stage2_net_loss_pp'):
            assert float(r[name])==original[name]
    monitors=[json.loads(s) for s in (OUT/'GPU_MONITOR.jsonl').read_text().splitlines()]
    assert monitors and all(all(p['pid']==r['worker_pid'] for p in r['processes']) for r in monitors)
    assert protected()==a['protected_before']
    return dict(status='pass',selected_quantization_records=quality_count,raw_recall_points=len(raw_rows),
        full_pair_SSE_verified=True,two_FP16_beta_storage_verified=True,aggregate_matches_raw_points=True,
        protected_unchanged=True,exclusive_gpu_samples=len(monitors),no_foreign_gpu_processes=True)

if __name__=='__main__':print(main())
