import argparse
import gc
import json
import os
import time
import numpy as np
import torch
from .common import *
from .api import extension
from .trainer import fit
from .quality import evaluate


def clean():gc.collect();torch.cuda.empty_cache();torch.cuda.synchronize()

def main(ds,frac,variant):
    configure();name=f'{ds}_f{frac:g}_{variant}';dest=OUT/'runs'/name;dest.mkdir(parents=True,exist_ok=True)
    if (dest/'RESULT.json').exists():return
    assert not (dest/'TRIALS.json').exists(),'Never overwrite partial formal observations'
    from baseline.stpq.pure_quant_comparison.common import inputs
    from baseline.index_build_kernels.optimized import load_extension
    from baseline.stpq.cuda_v2 import extension as scanner
    extension();load_extension();scanner()
    xn,q,gt=inputs(ds);hashes={key:array_sha(a) for key,a in [('base',xn),('query',q),('gt',gt)]}
    dump(dest/'PROVENANCE.json',dict(pid=os.getpid(),gpu=GPU,batch_size=batch_size(),inputs=hashes,sources=sources(),variant=variant,frac=frac))
    historical=json.loads((OLD/'runs'/f'{ds}_f{frac:g}_pytorch_fp32'/'PROVENANCE.json').read_text())
    assert hashes==historical['inputs'],'Historical reference input differs'
    x=torch.from_numpy(np.array(xn,copy=True)).cuda();clean()
    for trial in range(2):
        dump(dest/'STATUS.json',dict(status='warmup',trial=trial,pid=os.getpid()))
        z=fit(x,variant,frac,batch=batch_size());del z;clean()
    rows=[];windows=[]
    for trial in range(3):
        dump(dest/'STATUS.json',dict(status='formal_build',trial=trial,pid=os.getpid()))
        torch.cuda.reset_peak_memory_stats();lo=time.monotonic()
        result=fit(x,variant,frac,batch=batch_size());hi=time.monotonic()
        windows.append(dict(trial=trial,start=lo,end=hi));dump(dest/'BUILD_WINDOWS.json',windows)
        meta=result['metadata'];assert len(meta['history'])==20
        row=dict(dataset=ds,frac=frac,variant=variant,trial=trial,seconds=meta['times']['total_partition_time'],
            torch_peak_active_mib=meta['peak_active_bytes']/2**20,torch_peak_reserved_mib=meta['reserved_peak_bytes']/2**20,
            torch_incremental_peak_mib=meta['incremental_peak_bytes']/2**20,metadata=meta)
        dump(dest/'STATUS.json',dict(status='quality_check',trial=trial,pid=os.getpid()))
        row.update(evaluate(x,q,gt,result,ds))
        if True:
            ref=json.loads((OLD/'runs'/f'{ds}_f{frac:g}_pytorch_fp32'/'TRIALS.json').read_text())[trial]
            assert row['initial_ids_sha256']==ref['initial_ids_sha256']
            row.update(objective_delta=row['objective_fp64']-ref['objective_fp64'],recall_delta_pp=(row['recall10']-ref['recall10'])*100)
            row['objective_pass']=abs(row['objective_delta'])<=1e-3
            row['recall_within_005pp']=abs(row['recall_delta_pp'])<=.05+1e-10
            row['quality_pass']=row['objective_pass']
            row['quality_reference']='P3-A archived PyTorch FP32, same frac/trial'
            async_path=OLD/'runs'/f'{ds}_f1_fp32_async'/'TRIALS.json'
            row['fp32_async_available']=frac==1
            row['fp32_async_recall_delta_pp']=json.loads(async_path.read_text())[trial]['recall_delta_pp'] if frac==1 else None
            row['delta_vs_fp32_async_pp']=row['recall_delta_pp']-row['fp32_async_recall_delta_pp'] if frac==1 else None
            row['batch_size']=batch_size()
        else:row.update(objective_delta=0.,recall_delta_pp=0.,quality_pass=True)
        cp=CACHE/'partitions'/name;cp.mkdir(parents=True,exist_ok=True)
        np.savez(cp/f'trial{trial}.npz',centers=result['centers'].cpu().numpy(),labels=result['labels'].cpu().numpy())
        rows.append(row);dump(dest/'TRIALS.json',rows);del result;clean()
    dump(dest/'STATUS.json',dict(status='isolated_stage_profile',pid=os.getpid()))
    profile_lo=time.monotonic();profiled=fit(x,variant,frac,profile=True,batch=batch_size());profile_hi=time.monotonic();dump(dest/'PROFILE_WINDOW.json',dict(start=profile_lo,end=profile_hi));profile=profiled['profile'];profile['profiled_wall_s']=profiled['metadata']['times']['total_partition_time']
    keys=['assignment_span_s','update_and_norm_s','iteration_bookkeeping_gpu_s','fp16_prepare_s','center_fp16_s','final_assign_and_layout_s']
    profile['other_residual_s']=profile['profiled_wall_s']-sum(profile.get(k,0.) for k in keys)
    profile['profile_is_separate_from_formal_trials']=True
    dump(dest/'PROFILE.json',profile);del profiled;clean()
    dump(dest/'RESULT.json',dict(status='complete',dataset=ds,variant=variant,frac=frac,trials=3,quality_pass=all(r['quality_pass'] for r in rows)))
    dump(dest/'STATUS.json',dict(status='complete',pid=os.getpid()))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('dataset');p.add_argument('frac',type=float);p.add_argument('variant');a=p.parse_args();main(a.dataset,a.frac,a.variant)
