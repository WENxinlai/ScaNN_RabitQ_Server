"""CPU-only, allowlisted base-only template ablation. No benchmark imports."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['OMP_NUM_THREADS']='4'
os.environ['OPENBLAS_NUM_THREADS']='4'
os.environ['MKL_NUM_THREADS']='4'
import sys,json,hashlib,itertools,gzip,csv,time,importlib.util,zipfile,io
from pathlib import Path
import numpy as np
def ranks(values):
    values=np.asarray(values);order=np.argsort(values,kind='stable');result=np.empty(len(values),float);i=0
    while i<len(values):
        j=i+1
        while j<len(values) and values[order[j]]==values[order[i]]:j+=1
        result[order[i:j]]=(i+j-1)/2+1;i=j
    return result
def pearson(a,b):return float(np.corrcoef(a,b)[0,1])
def spearman(a,b):return pearson(ranks(a),ranks(b))
ROOT=Path('/home/lwx');HERE=ROOT/'baseline/stpq/template_ablation';OUT=ROOT/'V100/stpq/template_ablation'
PRIOR=ROOT/'V100/stpq/p2a_validation';ALLOC=ROOT/'baseline/stpq/p2a_validation/allocator.py'
spec=importlib.util.spec_from_file_location('frozen_allocator',ALLOC);allocator=importlib.util.module_from_spec(spec);spec.loader.exec_module(allocator)
DS=['LAION','COHERE','GIST'];ETAS=[.65,.70,.75]
TEMPLATES=[('A',b) for b in [(16,8,4),(16,8,5),(16,8,6),(16,6,4),(12,8,4)]]+[('B',b) for b in [(10,8,7),(9,8,7),(10,8,6),(11,8,6),(12,8,6),(12,8,5)]]
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()
def ah(x):return hashlib.sha256(np.ascontiguousarray(x).view(np.uint8)).hexdigest()
def dump(name,obj):
    p=OUT/name;p.with_suffix(p.suffix+'.tmp').write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n');p.with_suffix(p.suffix+'.tmp').replace(p)
def progress(stage,**kw):
    z=dict(stage=stage,**kw);dump('STATUS.json',z);print(json.dumps(z),flush=True)
def data_paths(ds):
    return [ROOT/'.cache/e2e_final'/('stage2_text' if ds=='COHERE' else 'stage2_local')/'input'/ds/'base.npy',ROOT/'.cache/stpq/fixed_cuvs_partition_ablation'/ds/'partition.npz',ROOT/'.cache/stpq/equal_bit_offline'/ds/'pca.npz']

def quantize(x,bits):
    """Same FP32 clipping and FP64 cosine objective/reduction as P2-A."""
    x=np.asarray(x,dtype=np.float32);xd=x.astype(np.float64)
    if bits==16:return x.astype(np.float16).astype(np.float32),None,None
    maximum=np.max(np.abs(x),1);maximum=np.where(maximum==0,np.float32(1),maximum)
    best=np.full(len(x),-1.,np.float64);dtype=np.int32 if bits>=14 else np.int16
    code=np.zeros_like(x,dtype=dtype);mid=(2**bits-1)/2
    for j in range(41):
        delta=maximum*np.float32(2*(.55+.45*j/40)/2**bits)
        u=np.clip(np.floor(x/delta[:,None])+2**(bits-1),0,2**bits-1).astype(dtype)
        w=u.astype(np.float64)-mid;a=(w*xd).sum(1);den=(w*w).sum(1);obj=a*a/den;better=obj>best
        code[better]=u[better];best=np.maximum(best,obj)
    w=code.astype(np.float64)-mid;scale=((w*xd).sum(1)/(w*w).sum(1)).astype(np.float32)
    rec=(code.astype(np.float32)-np.float32(mid))*scale[:,None]
    return rec,code,scale

def pack_codes(u,b):
    n,d=u.shape;out=np.zeros((n,(d*b+7)//8),dtype=np.uint8);v=u.astype(np.uint32)
    for i in range(d):
        start=i*b;byte=start//8;shift=start%8;word=v[:,i]<<shift
        for j in range((shift+b+7)//8):out[:,byte+j]|=((word>>(8*j))&255).astype(np.uint8)
    return out

def unpack_codes(x,b,d):
    out=np.zeros((len(x),d),np.int32)
    for i in range(d):
        start=i*b;byte=start//8;shift=start%8;v=np.zeros(len(x),np.uint32)
        for j in range((shift+b+7)//8):v|=x[:,byte+j].astype(np.uint32)<<(8*j)
        out[:,i]=(v>>shift)&(2**b-1)
    return out

def calibrate(lock):
    rng=np.random.default_rng(100);x=rng.standard_normal((8192,256),dtype=np.float32);xd=x.astype(np.float64);den=float(np.square(xd).sum())
    assert ah(x)==lock['calibration']['synthetic_sha256']
    c={16:0.};details={}
    for b in range(2,16):
        progress('calibration',bits=b)
        rec,code,scale=quantize(x,b);sse=float(np.square(rec.astype(np.float64)-xd).sum());c[b]=sse/den*4**b
        assert code.min()>=0 and code.max()<2**b
        probe=np.vstack([code[:3,:33].astype(np.int32),np.full((1,33),2**b-1,np.int32),np.zeros((1,33),np.int32)])
        assert np.array_equal(unpack_codes(pack_codes(probe,b),b,33),probe)
        details[b]=dict(c=c[b],sse=sse,denominator=den,normalized_squared_error=sse/den,code_dtype=str(code.dtype),pack_roundtrip=True)
        if str(b) in lock['constants']:assert c[b]==lock['constants'][str(b)],(b,c[b],lock['constants'][str(b)])
    zeros=np.zeros((2,32),np.float32)
    for b in range(2,17):assert np.array_equal(quantize(zeros,b)[0],zeros)
    return c,dict(seed=100,n=8192,d=256,synthetic_sha256=ah(x),bits=details,exact_prior_constants_match=True,all_zero_segment_test=True)

def key(r):return (r['theoretical_distortion'],r['resident_bytes'],r['dims'],r['bits'])
def config(meta,dims,bits,c):
    ev=np.array(meta['eigenvalues']);prefix=np.r_[0.,ev.cumsum()];ends=np.cumsum(dims)
    energies=np.diff(prefix[np.r_[0,ends]])
    dist=sum(0. if b==16 else c[b]*e*4.**-b for e,b in zip(energies,bits))
    return dict(dims=list(dims),bits=list(bits),resident_bytes=allocator.resident(meta,dims,bits),theoretical_distortion=float(dist),theoretical_normalized_mse=float(dist/prefix[-1]),h_energy=float(prefix[dims[0]]/prefix[-1]),hm_energy=float(prefix[sum(dims[:2])]/prefix[-1]))

def solve_all(spectra,c,lock):
    allrows=[];counts={}
    gz=gzip.open(OUT/'FEASIBLE_GRID.csv.gz','wt',newline='');w=csv.writer(gz,lineterminator='\n');w.writerow(['dataset','tiers','bits','dims','resident_bytes','theoretical_distortion','h_energy','hm_energy'])
    for ds,meta in spectra.items():
        progress('theory',dataset=ds);d=len(meta['eigenvalues']);step=meta['alignment'];best={};cnt=0
        def offer(name,eta,r):
            k=(name,eta)
            if k not in best or key(r)<key(best[k]):best[k]=r
        for tiers in [2,3]:
            splits=[(h,d-h) for h in range(step,d,step)] if tiers==2 else [(h,m,d-h-m) for h in range(step,d-step,step) for m in range(step,d-h,step)]
            for asc in itertools.combinations(range(2,17),tiers):
                bits=tuple(reversed(asc))
                for dims in splits:
                    if allocator.resident(meta,dims,bits)>meta['cap_bytes']:continue
                    r=config(meta,dims,bits,c);cnt+=1;w.writerow([ds,tiers,':'.join(map(str,bits)),':'.join(map(str,dims)),r['resident_bytes'],r['theoretical_distortion'],r['h_energy'],r['hm_energy']])
                    for eta in ETAS:
                        if tiers==2:
                            offer('unconstrained_2tier_no_eta',eta,r)
                            if r['h_energy']+1e-15>=eta:offer('unconstrained_2tier',eta,r)
                        else:
                            offer('unconstrained_3tier_no_eta',eta,r)
                            if r['h_energy']+1e-15>=eta:offer('unconstrained_3tier_stage1_h',eta,r)
                            if r['hm_energy']+1e-15>=eta:offer('unconstrained_3tier_stage1_hm',eta,r)
                            for mode,t in TEMPLATES:
                                if bits==t and r['h_energy' if mode=='A' else 'hm_energy']+1e-15>=eta:offer('template_'+':'.join(map(str,t)),eta,r)
        counts[ds]=cnt
        names=['uniform_8bit','unconstrained_2tier','unconstrained_2tier_no_eta']+['template_'+':'.join(map(str,b)) for _,b in TEMPLATES]+['ours_2templates','unconstrained_3tier_stage1_h','unconstrained_3tier_stage1_hm','unconstrained_3tier_no_eta']
        uniform=config(meta,[d],[8],c)
        assert uniform['resident_bytes']<=meta['cap_bytes']
        for eta in ETAS:
            ours=allocator.solve(meta,c,eta);old=next(r for r in lock['selections'] if r['dataset']==ds and r['eta']==eta)
            for k,v in old.items():
                if k not in ['dataset','default','solve_ms']:assert ours[k]==v,(ds,eta,k,ours[k],v)
            assert ours['status']=='selected';best[('ours_2templates',eta)]=dict(config(meta,ours['dims'],ours['bits'],c),mode=ours['mode'])
            best[('uniform_8bit',eta)]=uniform
            for name in names:
                r=best.get((name,eta));row=dict(dataset=ds,eta=eta,scheme=name,status='feasible' if r else 'infeasible',cap_bytes=meta['cap_bytes'])
                if r:
                    row.update(r);row['resident_mib']=r['resident_bytes']/2**20;row['ratio_vs_uniform8']=r['theoretical_distortion']/uniform['theoretical_distortion']
                    for ref in ['stage1_h','stage1_hm','no_eta']:
                        lower=best.get(('unconstrained_3tier_'+ref,eta))
                        if lower:
                            lo=lower['theoretical_distortion'];u=uniform['theoretical_distortion'];row['gap_vs_'+ref+'_pct']=(r['theoretical_distortion']/lo-1)*100;row['gain_captured_vs_'+ref+'_pct']=(u-r['theoretical_distortion'])/(u-lo)*100
                    row['gap_vs_unconstrained_pct']=row['gap_vs_no_eta_pct'];row['gain_captured_pct']=row['gain_captured_vs_no_eta_pct']
                allrows.append(row)
    gz.close();return allrows,counts


def measure(spectra,prov,theory):
    rows=[];audits={};rotation_cache={}
    for ds,meta in spectra.items():
        progress('base_validation',dataset=ds);basepath,partpath,pcapath=data_paths(ds)
        assert sha(pcapath)==prov[ds]['pca_file_sha256']
        x=np.load(basepath,mmap_mode='r');z=np.load(partpath);centers=z['centers'];labels=z['labels'];z.close();z=np.load(pcapath);p=z['p'];ev=z['eigenvalues'];z.close()
        hashes=dict(base_sha256=ah(x),centers_sha=ah(centers),labels_sha=ah(labels))
        assert all(hashes[k]==prov[ds][k] for k in hashes);assert ah(ev)==prov[ds]['eigenvalues_sha256'];assert np.array_equal(ev,np.array(meta['eigenvalues']))
        valid=np.concatenate([np.flatnonzero(np.any(x[i:i+32768]!=0,axis=1))+i for i in range(0,len(x),32768)])
        assert len(valid)==meta['nonzero_n'];rng=np.random.default_rng(100);ids=valid[rng.choice(len(valid),10000,replace=False)]
        residual=x[ids].astype(np.float64)-centers[labels[ids]].astype(np.float64)
        assert np.all(np.sum(residual*residual,axis=1)>0)
        projected=residual@p.astype(np.float64);den=float(np.square(residual).sum());orth=float(np.max(np.abs(p.astype(np.float64).T@p.astype(np.float64)-np.eye(len(p)))))
        assert orth<1e-5
        candidates=[r for r in theory if r['dataset']==ds and r['eta']==.7 and r['status']=='feasible']
        names=['uniform_8bit','unconstrained_2tier','ours_2templates','template_16:8:4','template_10:8:7']
        neighbors=[n for n in ['template_9:8:7','template_10:8:6','template_12:8:6','template_12:8:4'] if any(r['scheme']==n for r in candidates)][:3]
        names+=neighbors+['unconstrained_3tier_stage1_hm','unconstrained_3tier_stage1_h']
        chosen=[next(r for r in candidates if r['scheme']==n) for n in names if any(r['scheme']==n for r in candidates)]
        dump(ds+'_EVAL_LOCK.json',dict(selected_before_measurement=chosen,neighbor_selection='First three feasible in fixed order 9/8/7, 10/8/6, 12/8/6, 12/8/4; never ranked by measured MSE',sample_ids=ids.tolist(),sample_ids_sha256=ah(ids)))
        memo={};maxrot=0.
        for r in chosen:
            signature=(tuple(r['dims']),tuple(r['bits']));progress('base_mse',dataset=ds,scheme=r['scheme'],dims=r['dims'],bits=r['bits'])
            if signature not in memo:
                rebuilt=np.empty_like(projected);offset=0;segments=[]
                for k,(width,b) in enumerate(zip(*signature)):
                    rotkey=(width,k)
                    if rotkey not in rotation_cache:
                        rg=np.random.default_rng(100+k);q,rr=np.linalg.qr(rg.standard_normal((width,width)));q*=np.where(np.diag(rr)<0,-1.,1.)[None,:];rotation_cache[rotkey]=q
                    q=rotation_cache[rotkey];err=float(np.max(np.abs(q.T@q-np.eye(width))));assert err<1e-12;maxrot=max(maxrot,err)
                    segment=projected[:,offset:offset+width]@q;recon,code,scale=quantize(segment,b)
                    if code is not None:
                        packed=pack_codes(code,b);decoded=unpack_codes(packed,b,width);assert np.array_equal(decoded,code)
                        assert packed.nbytes==len(ids)*((width*b+7)//8)
                        restored=(decoded.astype(np.float32)-np.float32((2**b-1)/2))*scale[:,None];assert np.array_equal(restored,recon)
                        segments.append(dict(dim=width,bits=b,code_sha256=ah(packed),scale_sha256=ah(scale),rotation_sha256=ah(q),packing_roundtrip=True))
                    else:segments.append(dict(dim=width,bits=b,fp16_sha256=ah(recon.astype(np.float16)),rotation_sha256=ah(q)))
                    rebuilt[:,offset:offset+width]=recon.astype(np.float64)@q.T;offset+=width
                projected_sse=float(np.square(rebuilt-projected).sum());restored=rebuilt@p.astype(np.float64).T;sse=float(np.square(restored-residual).sum())
                memo[signature]=dict(sample_count=len(ids),residual_sse=sse,residual_energy=den,normalized_mse=sse/den,projected_sse=projected_sse,segments=segments)
            rows.append(dict(dataset=ds,scheme=r['scheme'],dims=r['dims'],bits=r['bits'],**memo[signature]))
        audits[ds]=dict(input_hashes=hashes,file_sha256={str(t):sha(t) for t in [basepath,partpath,pcapath]},sample_ids_sha256=ah(ids),nonzero_base_count=len(valid),zero_residual_count=0,pca_orthogonality=orth,rotation_orthogonality=maxrot,unique_measured_configurations=len(memo))
        u=next(r['normalized_mse'] for r in rows if r['dataset']==ds and r['scheme']=='uniform_8bit')
        for r in rows:
            if r['dataset']==ds:r['measured_ratio_vs_uniform8']=r['normalized_mse']/u
        dump('MEASURED_PARTIAL.json',rows)
    return rows,audits

def correlations(theory,measured):
    result={}
    for ds in DS:
        a=[];b=[];seen=set();schemes=[]
        for r in measured:
            if r['dataset']!=ds:continue
            sig=(tuple(r['dims']),tuple(r['bits']))
            if sig in seen:continue
            seen.add(sig);t=next(t for t in theory if t['dataset']==ds and t['eta']==.7 and t['scheme']==r['scheme'])
            a.append(t['theoretical_normalized_mse']);b.append(r['normalized_mse']);schemes.append(r['scheme'])
        agree=discord=ties=0
        for i,j in itertools.combinations(range(len(a)),2):
            x=np.sign(a[i]-a[j])*np.sign(b[i]-b[j])
            if x>0:agree+=1
            elif x<0:discord+=1
            else:ties+=1
        result[ds]=dict(unique_configs=len(a),schemes=schemes,spearman=spearman(a,b),pearson=pearson(a,b),log_pearson=pearson(np.log(a),np.log(b)),concordant_pairs=agree,discordant_pairs=discord,tied_pairs=ties,pairwise_agreement=agree/(agree+discord) if agree+discord else None,theory_order=[schemes[i] for i in np.argsort(a)],measured_order=[schemes[i] for i in np.argsort(b)])
    return result

def main():
    assert not (OUT/'RESULTS.json').exists(),'Do not overwrite a completed run'
    allowed=[PRIOR/'SPECTRA_ONLY.json',PRIOR/'SPECTRA_PROVENANCE.json',PRIOR/'allocator/SELECTION_LOCK.json',ALLOC]+[p for ds in DS for p in data_paths(ds)]
    # Warm imports before installing guard; NumPy/SciPy only, no GPU libraries.
    np.linalg.qr(np.eye(2));np.random.default_rng(100).standard_normal((2,2),dtype=np.float32);spearman([1,2,3],[1,3,2])
    warm=io.BytesIO();np.savez(warm,p=np.eye(2));warm.seek(0)
    with np.load(warm) as z:assert z['p'].shape==(2,2)
    allowed={p.resolve() for p in allowed};opened=[];blocked=[]
    def guard(event,args):
        if event!='open' or not isinstance(args[0],(str,bytes)):return
        p=Path(os.fsdecode(args[0])).resolve();mode=args[1];flags=args[2];writing=(any(t in mode for t in 'wax+') if isinstance(mode,str) else bool(flags&3))
        ok=(p.is_relative_to(OUT) if writing else (p in allowed or p.is_relative_to(OUT)))
        if not ok:blocked.append(str(p));raise PermissionError('CPU/base-only allowlist: '+str(p))
        opened.append(dict(path=str(p),writing=writing))
    sys.addaudithook(guard)
    for forbidden in [ROOT/'.cache/template_ablation_forbidden_query.npy',ROOT/'.cache/template_ablation_forbidden_gt.npy',Path('/dev/nvidia0')]:
        try:open(forbidden,'rb')
        except PermissionError:pass
        else:raise AssertionError('guard failed')
    lock=json.loads((PRIOR/'allocator/SELECTION_LOCK.json').read_text());spectra=json.loads((PRIOR/'SPECTRA_ONLY.json').read_text());prov=json.loads((PRIOR/'SPECTRA_PROVENANCE.json').read_text())
    if (OUT/'CALIBRATION.json').exists() and (OUT/'THEORY_LOCK.json').exists():
        calibration=json.loads((OUT/'CALIBRATION.json').read_text());c={int(b):v['c'] for b,v in calibration['bits'].items()};c[16]=0.
        for b,v in lock['constants'].items():assert c[int(b)]==v
        saved=json.loads((OUT/'THEORY_LOCK.json').read_text());theory=saved['rows'];counts=saved['feasible_enumeration_counts']
        for old in lock['selections']:
            current=allocator.solve(spectra[old['dataset']],c,old['eta'])
            for k,v in old.items():
                if k not in ['dataset','default','solve_ms']:assert current[k]==v
        progress('resumed_validated_calibration_and_theory')
    else:
        c,calibration=calibrate(lock);dump('CALIBRATION.json',calibration)
        theory,counts=solve_all(spectra,c,lock);dump('THEORY_LOCK.json',dict(rows=theory,feasible_enumeration_counts=counts,locked_before_real_base_evaluation=True))
    measured,audits=measure(spectra,prov,theory);corr=correlations(theory,measured)
    assert len(blocked)==3 and 'torch' not in sys.modules and 'cupy' not in sys.modules
    results=dict(status='complete',cpu_only=True,cuda_visible_devices=os.environ['CUDA_VISIBLE_DEVICES'],no_query_gt_or_retrieval_files_read=True,allowed_read_paths=sorted(map(str,allowed)),opened_files=opened,blocked_guard_tests=blocked,calibration=calibration,constants=c,theory=theory,measured=measured,correlations=corr,input_audits=audits,feasible_enumeration_counts=counts,allocator_sha256=sha(ALLOC),spectra_sha256=sha(PRIOR/'SPECTRA_ONLY.json'),selection_lock_sha256=sha(PRIOR/'allocator/SELECTION_LOCK.json'),p2a_selections_exactly_reproduced=True,notes=['Global optimum only within strictly descending 2/3-tier integer bit widths, positive 32D segments and fixed memory accounting; not arbitrary per-dimension allocation.','b16 has zero theoretical distortion and no scale; actual FP16 rounding is included.','No beta compensation is applied to residual reconstruction MSE; resident accounting retains both beta bytes as requested.','Projection and inverse use cached FP32 PCA entries in FP64 arithmetic; every segment including FP16 has QR rotation, seed100+segment_index.'])
    dump('RESULTS.json',results);progress('complete')
if __name__=='__main__':main()
