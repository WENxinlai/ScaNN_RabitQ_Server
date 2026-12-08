"""Untimed diagnostic: native affine-factor consistency; never replaces formal observations."""
import time
import csv
import os
import numpy as np
import torch
from ..common import *
from ..codec import build,Estimator,copy_pointer
from ..worker import gpu
from baseline.stpq.fixed_cuvs_partition.queue import snapshot


def main(ds):
    # Separate detached process, only proceeds after the benchmark queue has ended.
    while True:
        status=json.loads((OUT/'QUEUE_STATUS.json').read_text())
        if status['status'] in ['complete','failed']:break
        time.sleep(5)
    if status['status']!='complete':raise RuntimeError('formal queue failed; do not overlap diagnosis')
    s=snapshot(6);assert not s['processes'] and s['used_mib']==0,s
    os.sched_setaffinity(0,set(range(16,24)) & os.sched_getaffinity(0))
    configure();base,queries,_=inputs(ds);cc,ll,hashes=partition(ds)
    x=gpu(base);q=gpu(queries);c=gpu(cc);l=gpu(ll).long()
    pairs=np.load(CACHE/ds/'pairs.npz')['gt'].reshape(-1)
    positions=np.concatenate([np.arange(96256,98304),np.arange(401408,403456)]) if ds=='LAION' else np.arange(min(100000,len(pairs)))
    db=gpu(pairs[positions]);qi=gpu(positions//100)
    rows=[];anomalies=[];dest=OUT/'diagnostics'/ds;dest.mkdir(parents=True,exist_ok=True)
    raw=CACHE/'diagnostics'/ds;raw.mkdir(parents=True,exist_ok=True)
    for rep in range(6):
        idx,mapping,zeros,_=build(x,c,l,'rabitq_fast',CONFIG[ds][1])
        est=Estimator(idx,mapping,zeros,c,l,len(x),x.shape[1],'rabitq_fast')
        pred=[];truths=[]
        for st in range(0,len(db),2048):
            v,_=est.score(q[qi[st:st+2048]],db[st:st+2048]);pred.append(v)
            truths.append((q[qi[st:st+2048]]*x[db[st:st+2048]]).sum(1))
        out=torch.cat(pred);truth=torch.cat(truths);err=(out-truth).abs()
        # Independently check every encoded row: raw factors must enforce self-distance ~0.
        bad=[];maxerr=0.
        for st in range(0,len(x),2048):
            if st%(2048*128)==0:
                snap=snapshot(6);assert all(p['pid']==os.getpid() for p in snap['processes']),snap
            ids=torch.arange(st,min(st+2048,len(x)),device='cuda')
            score,_=est.score(x[ids],ids);e=(score-x[ids].square().sum(1)).abs()
            maxerr=max(maxerr,e.max().item());bad.extend(ids[e>.01].cpu().tolist())
        selected=torch.unique(torch.cat([db[err>.01],torch.tensor(bad,device='cuda',dtype=torch.long)]))
        for b in selected.tolist():
            row=est.order[est.physical[b:b+1]];cl=l[b:b+1];xu=est.decode_native(row,cl)[0]
            xr=x[b]@est.rotation;cr=est.rc[cl][0];r=xr-cr;f=est.factors[row][0]
            # FP64 independent factor identity using copied raw codes and original residual.
            denom=(r.double()*xu.double()).sum();norm=r.double().square().sum()
            expected_add=norm+2*norm*(cr.double()*xu.double()).sum()/denom
            expected_scale=-2*norm/denom
            selfscore,_=est.score(x[b:b+1],torch.tensor([b],device='cuda'))
            anomalies.append(dict(rebuild=rep,db=b,cluster=int(cl.item()),stored_row=int(row.item()),
                factor_add=float(f[0]),factor_scale=float(f[1]),expected_add=float(expected_add),
                expected_scale=float(expected_scale),self_score=float(selfscore.item()),
                base_norm=float(x[b].square().sum()),rotation_center_max_error=est.rotation_error))
            np.savez(raw/f'rebuild{rep}_db{b}.npz',raw_xu=xu.cpu().numpy(),raw_factors=f.cpu().numpy(),
                     rotated_residual=r.cpu().numpy(),rotated_center=cr.cpu().numpy())
        rows.append(dict(rebuild=rep,focused_pairs=len(db),focused_rmse=float((out.double()-truth.double()).square().mean().sqrt()),
            focused_max_absolute_error=err.max().item(),full_base_max_self_error=maxerr,bad_self_rows=len(bad)))
        csv_write(dest/'NATIVE_REBUILD_CHECKS.csv',rows)
        if anomalies:csv_write(dest/'NATIVE_FACTOR_ANOMALIES.csv',anomalies)
        idx.close();del est,idx,mapping,zeros;clean()
    dump(dest/'RESULT.json',dict(status='complete',diagnostic_only=True,rebuilds=6,
        dataset=ds,pid=os.getpid(),source_sha=file_sha(__file__),formal_observations_unchanged=True,anomalous_rows=len(anomalies),checks=rows,**hashes))

if __name__=='__main__':
    import sys
    with torch.no_grad():main(sys.argv[1])
