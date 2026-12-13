"""Quality only: reuse locked P3-B trial2, reproduce old figure's exact scanner."""
import sys,json,os
import numpy as np
import torch
from .common import *

@torch.no_grad()
def main(ds,frac):
    from baseline.spherical_cuda_p3b.common import configure
    from baseline.stpq.pure_quant_comparison.common import inputs
    from baseline.partition_opt.bench_partition import evaluate
    from baseline.stpq.cuda_v2 import extension
    configure();extension()
    dest=OUT/'runs'/f'{ds}_f{frac:g}';dest.mkdir(parents=True,exist_ok=True)
    assert not (dest/'RESULT.json').exists(),'Never overwrite a completed observation'
    xn,qn,gn=inputs(ds);hashes={k:array_sha(a) for k,a in [('base',xn),('query',qn),('gt',gn)]}
    old=json.loads((OLD_QUALITY/ds/'spherical/RESULT.json').read_text())
    assert all(hashes[k]==old['manifest'][k+'_sha256'] for k in hashes)
    key=f'{ds}_f{frac:g}_b3_dual_stream_overlap';trials=json.loads((P3B/'runs'/key/'TRIALS.json').read_text());ref=trials[2]
    cache=PARTITIONS/key/'trial2.npz';z=np.load(cache)
    assert array_sha(z['centers'])==ref['centers_sha256'] and array_sha(z['labels'])==ref['labels_sha256']
    c=torch.from_numpy(z['centers'].copy()).cuda();labels=torch.from_numpy(z['labels'].copy()).cuda()
    x=torch.from_numpy(np.array(xn,copy=True)).cuda();q=torch.from_numpy(np.array(qn,copy=True)).cuda();gt=torch.from_numpy(np.array(gn,dtype=np.int64,copy=True)).cuda()
    batches=[1000,10000] if ds=='LAION' else [1000]
    points,_,clusters=evaluate(x,q,gt,c,labels,batches,top_cs=TOP_CS)
    counts=torch.bincount(labels,minlength=len(c))
    for r in points:
        selected=(q[:r['batch']]@c.T).topk(r['top_c'],dim=1).indices
        scans=counts[selected].sum(1)
        r['total_candidate_accesses']=int(scans.sum());r['mean_scanned_vectors_fp64']=float(scans.double().mean())
        assert r['mean_scanned_vectors']==float(scans.float().mean())
        assert 0<=r['recall_at10']<=r['candidate_coverage_at10']+1e-7<=1+1e-7
        assert 0<=int(scans.min())<=int(scans.max())<=len(x)
    record=dict(status='complete',dataset=ds,frac=frac,source='measured_quality_from_P3B_trial2',gpu=GPU,pid=os.getpid(),
        input_sha256=hashes,partition_sha256=dict(centers=ref['centers_sha256'],labels=ref['labels_sha256']),
        partition_file=str(cache),partition_file_sha256=file_sha(cache),partition_trial=2,
        partition_training=dict(method='P3-B b3',k=2000,iterations=20,seed=100,batch_size=8192,frac=frac),
        points=points,clusters=clusters,sources=sources(),no_retraining=True,no_qps_benchmark=True,
        route='FP32 inner product, identical to original quality figure',scanner='baseline.stpq.cuda_v2.full_search; full-dimensional FP16 K-tiled; no STPQ/PQ/RaBitQ',
        mean_scans_definition='sum over selected unique clusters of their true sizes, averaged over queries; counts repeated accesses by different queries; excludes padding',
        zero_vectors=int((x.square().sum(1)==0).sum()))
    dump(dest/'RESULT.json',record);print(ds,frac,'quality complete',len(points))

if __name__=='__main__':main(sys.argv[1],float(sys.argv[2]))
