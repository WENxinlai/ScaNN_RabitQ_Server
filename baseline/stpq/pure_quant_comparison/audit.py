import math
import numpy as np
from .common import *
from .report import read,collect
from .queue import locked_sources


def main():
    for rel,entry in json.loads((FIXED_OUT/'setup/BUILD.json').read_text())['changes'].items():
        assert file_sha(ROOT/'cuvs_rabitq/cpp/src/neighbors'/rel)==entry['original_sha']
    lock=json.loads((OUT/'SOURCE_LOCK.json').read_text());assert locked_sources()==lock['hashes']
    assert file_sha(FIXED_CACHE/'libfixed.so')==lock['binary_sha']
    assert json.loads((OUT/'setup/CORRECTNESS.json').read_text())['status']=='pass'
    trials,summary=collect();assert len(trials)==45 and len(summary)==15
    for ds in CONFIG:
        _,_,h=partition(ds);gt=json.loads((OUT/'ground_truth'/ds/'RESULT.json').read_text())
        assert file_sha(gt['pairs_file'])==gt['pairs_file_sha']
        for k,v in h.items():assert gt[k]==v
        assert (OUT/ds/'QUANT_COMPARISON.png').exists()
    for row in trials:
        ds,m,rep=row['dataset'],row['method_key'],int(row['trial']);dest=OUT/'runs'/ds/m
        blocks=read(dest/f'ERROR_BLOCKS_{rep}.csv')
        for kind in ['random','neighbor']:
            b=[x for x in blocks if x['pair_kind']==kind];n=sum(int(x['count']) for x in b)
            assert n==(100000 if kind=='random' or ds=='GIST' else 1000000)
            val=math.sqrt(sum(float(x['squared_error_sum']) for x in b)/n)
            assert math.isclose(val,row[kind+'_rmse'],rel_tol=1e-12)
        if m=='ours':
            for kind in ['random','neighbor']:
                b=[x for x in blocks if x['pair_kind']==kind]
                val=math.sqrt(sum(float(x['head_squared_error_sum']) for x in b)/sum(int(x['count']) for x in b))
                assert math.isclose(val,row[kind+'_head_rmse'],rel_tol=1e-12)
        inv=[r for r in read(dest/'INVENTORY.csv') if int(r['trial'])==rep]
        ptrs=[r['pointer'] for r in inv if r.get('pointer')]
        assert len(ptrs)==len(set(ptrs))
        payload=sum(int(r['bytes']) for r in inv if r['kind']=='index')/2**20
        assert math.isclose(payload,row['resident_mib'],rel_tol=1e-12)
        assert row['nvml_samples']>0 and row['total_s']>=row['encode_s']>0
        assert row['resident_mib']>0 and row['nvml_peak_mib']>0
        if m=='fp16':assert row['random_rmse']>0
    for ds in CONFIG:
        p=OUT/'diagnostics'/ds/'RESULT.json'
        if p.exists():
            info=json.loads(p.read_text())
            assert info['source_sha']==file_sha(HERE/'diagnostics/native_outlier.py')
            assert info['rebuilds']==6 and info['formal_observations_unchanged']
            assert all(info[k]==v for k,v in partition(ds)[2].items())
    monitor=[json.loads(s) for s in (OUT/'GPU_MONITOR.jsonl').read_text().splitlines()]
    assert all(all(p['pid']==r['worker'] for p in r['processes']) for r in monitor)
    dump(OUT/'FINAL_AUDIT.json',dict(status='pass',formal_trials=45,method_dataset_jobs=15,
        gpu_monitor_samples=len(monitor),source_hashes_unchanged=True,partition_hashes_unchanged=True,
        raw_rmse_aggregation_verified=True,nvml_windows_verified=True,
        scope='measurement provenance, completeness and raw aggregation; not a certificate that native fast encoding is consistent',
        native_fast_diagnostics={ds:json.loads((OUT/'diagnostics'/ds/'RESULT.json').read_text())['anomalous_rows']
            if (OUT/'diagnostics'/ds/'RESULT.json').exists() else 'pending' for ds in CONFIG}))

if __name__=='__main__':main()
