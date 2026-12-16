"""Independent CPU arithmetic/statistics checks and immutable-source audit."""
import csv
import json
import math
import numpy as np
from .common import *
from .report import read_csv,numeric,aggregate

def quantizer_check():
    import torch
    from baseline.stpq.equal_bit_p06.codec import clip_block,pack,unpack
    torch.set_num_threads(2)
    x=np.random.default_rng(421).standard_normal((19,37),dtype=np.float32);x[0]=0
    checks=[]
    for bits in [4,7,8,10]:
        maximum=np.max(np.abs(x),1);best=np.full(len(x),-1.,np.float64);code=np.zeros_like(x,dtype=np.int16)
        mid=(2**bits-1)/2;xd=x.astype(np.float64)
        for j in range(41):
            delta=maximum*np.float32(2*(.55+.45*j/40)/2**bits)
            u=np.clip(np.floor(x/np.where(delta>0,delta,1)[:,None])+2**(bits-1),0,2**bits-1).astype(np.int16)
            w=u.astype(np.float64)-mid;a=(w*xd).sum(1);b=(w*w).sum(1);obj=a*a/b
            improve=obj>best;code[improve]=u[improve];best=np.maximum(best,obj)
        w=code.astype(np.float64)-mid;scale=((w*xd).sum(1)/(w*w).sum(1)).astype(np.float32)
        tc,ts,_=clip_block(torch.from_numpy(x),bits)
        assert np.array_equal(tc.numpy(),code)
        assert np.array_equal(ts.numpy(),scale)
        assert torch.equal(unpack(pack(tc,bits),bits,x.shape[1]),tc)
        assert ts[0]==0
        checks.append(dict(bits=bits,numpy_torch_codes_scales_exact=True,pack_roundtrip=True,zero_scale=True))
    return checks

def main():
    rows,_=aggregate();assert len(rows)==12
    source=json.loads((OUT/'SOURCE_LOCK.json').read_text());assert source==own_sources()
    before=json.loads((OUT/'PROTECTED_BEFORE.json').read_text());after=protected();assert before==after
    state=json.loads((OUT/'QUEUE_STATUS.json').read_text());assert state['status']=='complete' and state['pids']==[]
    assert json.loads((OUT/'setup/CORRECTNESS.json').read_text())['status']=='pass'
    checks=[];inputs_by_ds={};evidence=[]
    for ds in DATASETS:
        prior=ROOT/('V100/stpq/p1b_laion_sc_gpu' if ds=='LAION' else 'V100/stpq/p1a_tri_tier_gpu')/ds/'INDEX_AUDIT.json'
        historical=json.loads(prior.read_text())
        for method in METHODS:
            dest=OUT/'runs'/ds/method;inp=json.loads((dest/'INPUTS.json').read_text())
            signature={k:inp[k] for k in ['input_sha256','centers_sha','labels_sha','pairs_file_sha','pair_hashes']}
            if ds in inputs_by_ds:assert inputs_by_ds[ds]==signature
            else:inputs_by_ds[ds]=signature
            inv=read_csv(dest/'INVENTORY.csv')
            for trial in range(3):
                r=next(r for r in read_csv(dest/'TRIALS.csv') if int(r['trial'])==trial)
                for k,v in numeric(r).items():
                    if isinstance(v,(int,float)):assert math.isfinite(v),(ds,method,trial,k)
                records=[v for v in inv if int(v['trial'])==trial]
                assert len({v['pointer'] for v in records})==len(records)
                mem=sum(int(v['bytes']) for v in records if v['kind']=='index')
                assert mem==round(float(r['resident_mib'])*2**20)
                blocks=read_csv(dest/f'ERROR_BLOCKS_{trial}.csv')
                modes={b['estimator'] for b in blocks}
                for kind,n in [('random',100000),('neighbor',100000 if ds=='GIST' else 1000000)]:
                    for mode in modes:
                        subset=[b for b in blocks if b['kind']==kind and b['estimator']==mode]
                        assert sum(int(b['count']) for b in subset)==n
                        cursor=0
                        for b in subset:assert int(b['start'])==cursor;cursor+=int(b['count'])
                        value=(sum(float(b['squared_error_sum']) for b in subset)/n)**.5
                        key=kind+'_rmse'+('' if mode=='primary' else '_'+mode)
                        assert abs(value-float(r[key]))<1e-14
                if method=='ours':
                    a=json.loads((dest/f'BUILD_AUDIT_{trial}.json').read_text())
                    assert mem==RESIDENT[ds] and mem<=CAP[ds]*2**20
                    assert mem==historical['resident_bytes']
                    assert a['pstar_sha256']==historical['pstar_sha256']
                    assert a['orthogonality_max_error']<1e-5
                    assert a['all_models_fresh'] and not a['model_cache_reads']
                    assert a['used_dims']==DIMS[ds] and a['used_bits']==BITS[ds]
                    rel=abs(float(r['neighbor_rmse_reference_beta_total'])/EXPECTED_RMSE[ds]-1)
                    assert rel<.002,(ds,rel)
                    checks.append(dict(dataset=ds,trial=trial,resident_bytes=mem,p1_bytes_exact=True,pstar_hash_exact=True,
                        reference_neighbor_rmse_relative_difference=rel,beta_mode=a['beta_mode'],
                        actual_neighbor_rmse=float(r['neighbor_rmse']),neighbor_rmse_archive=EXPECTED_RMSE[ds]))
                assert int(r['zero_rows'])==(10 if ds=='GIST' else 0)
            evidence.append(dict(dataset=ds,method=method,inputs_sha=file_sha(dest/'INPUTS.json'),trials_sha=file_sha(dest/'TRIALS.csv'),
                inventory_sha=file_sha(dest/'INVENTORY.csv'),nvml_sha=file_sha(dest/'NVML_SAMPLES.csv')))
    monitor=[json.loads(line) for line in (OUT/'GPU_MONITOR.jsonl').read_text().splitlines()]
    assert all(set(s['pids'])<={s['worker_pid']} for s in monitor)
    # Recompute all summaries and check Ours storage against this run's native.
    for ds in DATASETS:
        ours=next(r for r in rows if r['dataset']==ds and r['method_key']=='ours')
        native=next(r for r in rows if r['dataset']==ds and r['method_key']=='rabitq_individual')
        assert ours['resident_mib_mean']<=native['resident_mib_mean']
        assert ours['neighbor_rmse_mean']<native['neighbor_rmse_mean']
    from PIL import Image
    figures=[OUT/ds/'QUANT_COMPARISON_V3.png' for ds in DATASETS]+[OUT/'QUANT_COMPARISON_V3_ALL.png']
    for p in figures:
        with Image.open(p) as im:assert im.format=='PNG';im.verify()
    artifacts=figures+[OUT/name for name in ['REPORT.md','SUMMARY.csv','RESULTS.json','FORMAL_TRIALS.csv','MEMORY_WINDOWS.csv','ENVIRONMENT.json'] if (OUT/name).exists()]
    result=dict(status='pass',formal_builds=36,warmups=12,independent_method_processes=12,
        quantizer_independent_cpu_checks=quantizer_check(),same_device=state['gpu'],exclusive_monitor_rows=len(monitor),
        gpu_released=state,protected_files=len(before),protected_sha_unchanged=True,source_sha_unchanged=True,
        all_new_source_sha256={str(p.relative_to(ROOT)):file_sha(p) for p in sorted(HERE.iterdir()) if p.is_file()},
        deliverable_sha256={str(p.relative_to(OUT)):file_sha(p) for p in artifacts},
        input_hashes=inputs_by_ds,consistency_checks=checks,raw_evidence=evidence,
        limitations=['Frozen deployed splits override fresh automatic recommendations.',
                    'GIST uses deployed head/total beta precision repair; others head/delta.',
                    'NVML sampled peaks can miss sub-10ms transients; see raw gaps.',
                    'Encoding subintervals are method-specific; total preparation is the primary timing comparison.'])
    dump(OUT/'AUDIT.json',result);print('AUDIT PASS: 36 fresh builds; immutable history; released GPU')

if __name__=='__main__':main()
