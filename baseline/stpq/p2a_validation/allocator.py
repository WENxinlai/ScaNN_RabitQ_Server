"""Standalone CPU selector: no imports of benchmark/data/quality modules."""
import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path
import numpy as np

BITS={'A':(16,8,4),'B':(10,8,7)}

def resident(meta,dims,bits):
    n=meta['n'];nn=meta['nonzero_n'];d=sum(dims);k=meta['nclusters']
    payload=nn*sum((w*b+7)//8+(4 if b!=16 else 0) for w,b in zip(dims,bits))
    return payload+nn*4+nn*4+(k+1)*4+k*d*4+k*4+d*d*4+nn*8+(n-nn)*8

def solve(meta,c,eta):
    start=time.perf_counter_ns();ev=np.array(meta['eigenvalues'],dtype=np.float64);d=len(ev);step=meta['alignment']
    prefix=np.r_[0.,ev.cumsum()];total=prefix[-1];uniform=c[8]*total*4.**-8
    feasible={};eligible={};best={}
    for mode,bits in BITS.items():
        pool=[]
        for h in range(step,d-step,step):
            for m in range(step,d-h,step):
                dims=(h,m,d-h-m);mem=resident(meta,dims,bits)
                if mem>meta['cap_bytes']:continue
                active=h if mode=='A' else h+m;fraction=prefix[active]/total
                if fraction+1e-15<eta:continue
                energies=(prefix[h],prefix[h+m]-prefix[h],total-prefix[h+m])
                distortion=sum(0. if b==16 else c[b]*e*4.**-b for e,b in zip(energies,bits))
                pool.append(dict(mode=mode,dims=list(dims),bits=list(bits),resident_bytes=mem,stage1_dim=active,stage1_energy_fraction=float(fraction),theoretical_distortion=float(distortion)))
        feasible[mode]=len(pool)
        good=[r for r in pool if mode!='A' or r['theoretical_distortion']<uniform];eligible[mode]=len(good)
        best[mode]=min(good,key=lambda r:(r['theoretical_distortion'],r['resident_bytes'],r['dims'])) if good else None
    picked=best['A'] or best['B'];elapsed=(time.perf_counter_ns()-start)/1e6
    return dict(status='selected' if picked else 'infeasible',eta=eta,**(picked or {}),uniform8_theoretical_distortion=float(uniform),
        distortion_ratio_vs_uniform8=None if not picked else picked['theoretical_distortion']/uniform,
        feasible_A=feasible['A'],feasible_B=feasible['B'],A_better_than_uniform8=eligible['A'],solve_ms=elapsed)

def calibrate():
    rng=np.random.default_rng(100);x=rng.standard_normal((8192,256),dtype=np.float32);xd=x.astype(np.float64);maximum=np.max(np.abs(x),1)
    constants={};details={};den=float(np.square(xd).sum())
    for bits in (4,7,8,10):
        best=np.full(len(x),-1.,np.float64);code=np.zeros_like(x,dtype=np.int16);mid=(2**bits-1)/2
        for j in range(41):
            delta=maximum*np.float32(2*(.55+.45*j/40)/2**bits)
            u=np.clip(np.floor(x/delta[:,None])+2**(bits-1),0,2**bits-1).astype(np.int16)
            w=u.astype(np.float64)-mid;a=(w*xd).sum(1);b=(w*w).sum(1);obj=a*a/b;better=obj>best
            code[better]=u[better];best=np.maximum(best,obj)
        w=code.astype(np.float64)-mid;scale=((w*xd).sum(1)/(w*w).sum(1)).astype(np.float32)
        reconstruction=(code.astype(np.float32)-np.float32(mid))*scale[:,None]
        normalized=float(np.square(reconstruction.astype(np.float64)-xd).sum())/den
        constants[bits]=normalized*4**bits;details[bits]=dict(normalized_squared_error=normalized,c=constants[bits])
    return constants,dict(seed=100,n=8192,d=256,bits=details,quantizer='41-rho [0.55,1] cosine-optimal midrise + FP32 LS scale; same implementation rule as P0.6',
        synthetic_sha256=hashlib.sha256(x.tobytes()).hexdigest(),dataset_independent=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--spectra',required=True);p.add_argument('--out',required=True);p.add_argument('--eta',type=float,default=.70);args=p.parse_args()
    source=Path(args.spectra).resolve();dest=Path(args.out).resolve();dest.mkdir(parents=True,exist_ok=True)
    # Initialize lazy NumPy machinery before installing a strict file-open guard.
    np.random.default_rng(100).standard_normal((1,1),dtype=np.float32)
    opened=[];blocked=[]
    def guard(event,values):
        if event!='open' or not isinstance(values[0],(str,bytes)):return
        path=Path(values[0]).resolve();mode=values[1];flags=values[2]
        writing=isinstance(mode,str) and any(ch in mode for ch in 'wax+')
        if not isinstance(mode,str):writing=bool(flags & 3)
        allowed=(writing and path.is_relative_to(dest)) or (not writing and path==source)
        if not allowed:blocked.append(str(path));raise PermissionError('Allocator only accepts spectra and writes its own output: '+str(path))
        opened.append(dict(path=str(path),writing=writing))
    sys.addaudithook(guard)
    try:open('/home/lwx/.cache/forbidden_query.npy','rb')
    except PermissionError:pass
    else:raise AssertionError('File access guard failed')
    constants,calibration=calibrate();spectra=json.loads(source.read_text());rows=[]
    for ds,meta in spectra.items():
        for eta in (.65,.70,.75):rows.append(dict(dataset=ds,default=eta==args.eta,**solve(meta,constants,eta)))
    for row in rows:
        if row['status']=='selected':
            meta=spectra[row['dataset']];assert row['resident_bytes']<=meta['cap_bytes'] and row['stage1_energy_fraction']>=row['eta']-1e-15
            assert all(x>0 and x%32==0 for x in row['dims'])
            if row['mode']=='A':assert row['distortion_ratio_vs_uniform8']<1
    result=dict(default_eta=args.eta,constants=constants,calibration=calibration,selections=rows,spectra_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        allowed_read_paths=[str(source)],opened_files=opened,blocked_access_test=blocked,query_or_gt_access=False,selection_before_quality_evaluation=True)
    text=json.dumps(result,indent=2,allow_nan=False)+'\n';path=dest/'SELECTION_LOCK.json';path.write_text(text)
    (dest/'SELECTION_LOCK.sha256').write_text(hashlib.sha256(text.encode()).hexdigest()+'\n')
    print(json.dumps(rows),flush=True)
if __name__=='__main__':main()
