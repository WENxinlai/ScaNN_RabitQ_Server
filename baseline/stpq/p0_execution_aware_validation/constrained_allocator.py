"""CPU-only, allowlisted spectra selector. Never imports quality readers."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import itertools,gzip,sys
from .common import *
from baseline.stpq.p2a_validation.allocator import resident,solve
from baseline.stpq.template_ablation.run import quantize

def candidate(ds,meta,dims,bits,c,active):
    ev=np.array(meta['eigenvalues']);p=np.r_[0,ev.cumsum()];p2=np.r_[0,(ev*ev).cumsum()]
    h=sum(dims[:active]);ends=np.r_[0,np.cumsum(dims)]
    dist=sum((p[b]-p[a])*(0 if bit==16 else c[bit]*4.**-bit) for a,b,bit in zip(ends[:-1],ends[1:],bits))
    mem=resident(meta,dims,bits);payload=sum(d*b for d,b in zip(dims,bits));uniform=c[8]*p[-1]*4.**-8
    available,why=support(bits,dims,ds,h)
    reasons=[]
    if mem>meta['cap_bytes']:reasons.append('resident_cap')
    if payload>8*sum(dims):reasons.append('payload_gt_8bit')
    if p[h]/p[-1]+1e-15<.7:reasons.append('E1_lt_0.70')
    if h>256:reasons.append('stage1_gt_256')
    return dict(dataset=ds,scheme=':'.join(map(str,bits)),mode='A' if list(bits)==[16,8,4] else ('B' if list(bits)==[10,8,7] else 'alternative'),
        bits=list(bits),dims=list(dims),execution_layout='h' if active==1 else 'hm',payload_bits=payload,average_bits=payload/sum(dims),
        resident_bytes=mem,stage1_dim=h,stage1_code_bytes=sum((d*b+7)//8 for d,b in zip(dims[:active],bits[:active])),
        stage2_code_bytes=sum((d*b+7)//8 for d,b in zip(dims[active:],bits[active:])),E1=p[h]/p[-1],E2=p2[h]/p2[-1],
        theoretical_distortion=dist,ratio_vs_uniform8=dist/uniform,hardware_feasible=not reasons,current_kernel_deployable=available,
        deployment_status='INFEASIBLE' if reasons else ('DEPLOYABLE_NOW' if available else 'REQUIRES_KERNEL_EXTENSION'),
        infeasible_reason=';'.join(reasons),kernel_reason=why)

def dims_grid(d,segments):
    if segments==2:
        for a in range(32,d,32):yield [a,d-a]
    else:
        for a in range(32,d-32,32):
            for b in range(32,d-a,32):yield [a,b,d-a-b]
def key(r):return r['theoretical_distortion'],r['resident_bytes'],r['dims'],r['bits']
def accepted(r,s,meta):
    return r['resident_bytes']<=meta['cap_bytes'] and (s<2 or r['average_bits']<=8) and (s<3 or r['E1']+1e-15>=.7) and (s<4 or r['stage1_dim']<=256) and (s<5 or r['current_kernel_deployable'])

def main():
    dest=OUT/'constrained_allocator';dest.mkdir(parents=True,exist_ok=True)
    source=ROOT/'V100/stpq/p2a_validation/SPECTRA_ONLY.json';prior=ROOT/'V100/stpq/p2a_validation/allocator/SELECTION_LOCK.json'
    np.random.default_rng(100).standard_normal((1,1),dtype=np.float32)
    opened=[];blocked=[]
    def guard(event,args):
        if event!='open' or not isinstance(args[0],(str,bytes)):return
        p=Path(os.fsdecode(args[0])).resolve();mode=args[1];writing=any(ch in mode for ch in 'wax+') if isinstance(mode,str) else bool(args[2]&3)
        if not ((writing and p.is_relative_to(dest)) or (not writing and p in [source,prior])):
            blocked.append(str(p));raise PermissionError('Selector read isolation: '+str(p))
        opened.append(dict(path=str(p),writing=writing,time=time.time()))
    sys.addaudithook(guard)
    try:open(ROOT/'.cache/forbidden_query.npy','rb')
    except PermissionError:pass
    else:raise AssertionError('Guard failed')
    started=time.time();meta=read(source);old=read(prior)
    x=np.random.default_rng(100).standard_normal((8192,256),dtype=np.float32);den=float(np.square(x.astype(np.float64)).sum());c={16:0.};cal={}
    for b in range(2,16):
        reconstructed,code,scale=quantize(x,b);sse=float(np.square(reconstructed.astype(np.float64)-x.astype(np.float64)).sum());c[b]=sse/den*4**b
        if str(b) in old['constants']:assert c[b]==old['constants'][str(b)]
        cal[b]=dict(c=c[b],SSE=sse,denominator=den,code_dtype=str(code.dtype));print('calibrated',b,flush=True)
    dump(dest/'CALIBRATION.json',dict(constants=c,details=cal,synthetic_sha256=ah(x),historical_match=True,n=8192,d=256,seed=100))
    templates=[[16,8,4],[10,8,7],[9,8,7],[10,8,6],[12,8,6],[12,8,4],[16,8,6],[9,7],[8,4],[8,8],[8,8,8]]
    allrows=[];selected=[];summary=[];s0=[]
    for ds,m in meta.items():
        orig=solve(m,c,.70);again=solve(m,c,.70);orig.pop('solve_ms');again.pop('solve_ms');assert orig==again
        hist=next(r for r in old['selections'] if r['dataset']==ds and r['eta']==.70)
        for k in ['mode','dims','bits','resident_bytes','stage1_dim']:assert orig[k]==hist[k]
        s0.append(dict(dataset=ds,rule='S0',**orig));selected.append(dict(dataset=ds,rule='S0',scope='original',**orig))
        pool=[]
        for bits in templates:
            active=1 if bits[0]==16 or len(bits)==2 else 2
            for dims in dims_grid(len(m['eigenvalues']),len(bits)):pool.append(candidate(ds,m,dims,bits,c,active))
        allrows+=pool
        for s in range(1,6):
            for mode in ['A','B','A_or_B','all_templates']:
                rr=[r for r in pool if accepted(r,s,m) and (mode=='all_templates' or (r['mode'] in ['A','B'] if mode=='A_or_B' else r['mode']==mode))]
                best=min(rr,key=key) if rr else None
                selected.append(dict(dict(rule=f'S{s}',scope=mode,dataset=ds,status='PASS' if best else 'INFEASIBLE',candidate_count=len(rr)),**(best or {})))
                summary.append(dict(dataset=ds,rule=f'S{s}',scope=mode,count=len(rr)))
        for bits in templates:
            for exact in [False,True] if ds=='LAION' else [False]:
                rr=[r for r in pool if r['bits']==bits and accepted(r,4,m) and (not exact or r['stage1_dim']==256)]
                selected.append(dict(dict(rule='S4_h256' if exact else 'S4_template',scope='template',dataset=ds,status='PASS' if rr else 'INFEASIBLE',candidate_count=len(rr),template=bits),**(min(rr,key=key) if rr else {})))
    csvwrite(dest/'ALL_CANDIDATES.csv',allrows);csvwrite(dest/'SELECTED_CONFIGS.csv',selected);csvwrite(dest/'FEASIBILITY_SUMMARY.csv',summary)
    # Optional full integer lower bounds, keep every rejected candidate too.
    bounds=[];integer_count=0
    with gzip.open(dest/'ALL_INTEGER_CANDIDATES.csv.gz','wt',newline='') as f:
        writer=None
        for ds,m in meta.items():
            for active in [1,2]:
                best=None;count=0
                for bits0 in itertools.combinations(range(2,17),3):
                    bits=list(reversed(bits0))
                    for dims in dims_grid(len(m['eigenvalues']),3):
                        r=candidate(ds,m,dims,bits,c,active);integer_count+=1
                        if writer is None:writer=csv.DictWriter(f,list(r),lineterminator='\n');writer.writeheader()
                        writer.writerow(r)
                        if accepted(r,4,m):
                            count+=1
                            if best is None or key(r)<key(best):best=r
                bounds.append(dict(dict(dataset=ds,execution_layout='h' if active==1 else 'hm',candidate_count=count,status='PASS' if best else 'INFEASIBLE'),**(best or {})))
    csvwrite(dest/'INTEGER_LOWER_BOUNDS.csv',bounds)
    # Deterministic replay of all named-template selections without quality data.
    replay=[]
    for row in selected:
        if row['rule'] in ['S1','S2','S3','S4','S5']:
            s=int(row['rule'][1]);ds=row['dataset'];scope=row['scope'];rr=[r for r in allrows if r['dataset']==ds and accepted(r,s,meta[ds]) and (scope=='all_templates' or (r['mode'] in ['A','B'] if scope=='A_or_B' else r['mode']==scope))]
            assert len(rr)==row['candidate_count']
            if rr:assert min(rr,key=key)['dims']==row['dims'] and min(rr,key=key)['bits']==row['bits']
    result=dict(selected=selected,integer_bounds=bounds,constants=c,start_epoch=started,end_epoch=time.time(),
        spectra_sha256=sha(source),prior_lock_sha256=sha(prior),named_candidates=len(allrows),integer_candidates=integer_count,deterministic_replay=True,query_or_quality_read=False)
    dump(dest/'SELECTION_LOCK.json',result)
    (dest/'SELECTION_LOCK.sha256').write_text(hashlib.sha256((json.dumps(result,indent=2,allow_nan=False)+'\n').encode()).hexdigest()+'\n')
    dump(dest/'FILE_ACCESS_AUDIT.json',dict(allowed_reads=[str(source),str(prior)],opened=opened,blocked_test=blocked,query_or_quality_read=False))
    dump(dest/'COMPLETE.json',dict(status='PASS',started=started,ended=time.time(),named_candidates=len(allrows),integer_candidates=integer_count))
if __name__=='__main__':main()
