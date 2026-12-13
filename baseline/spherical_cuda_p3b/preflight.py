"""Base-only selection. No query/GT reads; never chooses by quality results."""
import gc,json,time
import numpy as np
import torch
from .common import *
from .api import extension
from .trainer import fit
from baseline.stpq.fixed_cuvs_partition.common import input_dir

def clean():gc.collect();torch.cuda.empty_cache();torch.cuda.synchronize()

def main():
    configure();assert not (OUT/'BATCH_LOCK.json').exists()
    from baseline.index_build_kernels.optimized import load_extension
    extension();load_extension()
    a=np.load(input_dir('LAION')/'base.npy',mmap_mode='r');sha=array_sha(a)
    expected=json.loads((OLD/'runs/LAION_f1_pytorch_fp32/PROVENANCE.json').read_text())['inputs']['base']
    assert sha==expected
    x=torch.from_numpy(np.array(a,copy=True)).cuda();rows=[];dest=OUT/'preflight';dest.mkdir(exist_ok=True)
    for batch in [4096,8192]:
        for _ in range(2):z=fit(x,VARIANTS[2],1.,batch=batch);del z;clean()
        for trial in range(3):
            lo=time.monotonic();z=fit(x,VARIANTS[2],1.,batch=batch);hi=time.monotonic();m=z['metadata']
            rows.append(dict(batch_size=batch,trial=trial,seconds=m['times']['total_partition_time'],start=lo,end=hi,torch_peak_mib=m['peak_active_bytes']/2**20))
            dump(dest/'TRIALS.json',rows);del z;clean()
    times={b:float(np.median([r['seconds'] for r in rows if r['batch_size']==b])) for b in [4096,8192]}
    selected=min(times,key=lambda b:(times[b],b))
    dump(OUT/'BATCH_LOCK.json',dict(batch_size=selected,medians_s=times,criterion='minimum base-only b2 full build wall-clock median; ties4096',input_base_sha256=sha,query_or_gt_used=False,sources=sources()))
    print('Batch locked:',selected,times)
if __name__=='__main__':main()
