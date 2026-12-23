from .common import *
from collections import Counter

NAMES=[spec(*p) for p in itertools.product(M,F,PREC)]
B0=NAMES[0]
MAIN=[B0]+[spec(m,f,'P10') for m,f in [('G41','G41'),('M1','G41'),('G41','G5'),('G41','G3'),('G41','R2.8'),('M1','G5'),('M1','G3'),('M1','R2.8')]]
def ci(delta):
    vals,c=np.unique(delta,return_counts=True)
    n=len(delta)
    boot=np.random.default_rng(100).multinomial(n,c/n,size=2000)@vals
    return np.quantile(boot,[.025,.975])*10/n

def gather():
    points=[];segs=[];betas=[];raw={}
    for ds in DATASETS:
        root=OUT/ds
        audit=read(root/'AUDIT.json')
        assert audit['status']=='PASS'
        records=read(root/'SPECS.json')
        vec=np.load(root/'metrics.npz')['data']
        err=np.load(root/'error.npz')['data']
        assert np.isfinite(err).all() and len(records)==len(vec)==len(err)==108
        assert sorted(x['spec'] for x in records)==sorted(NAMES)
        assert records[0]['spec']==B0
        n=err.shape[1]
        assert vec.shape==(108,len(POINTS[ds]),n,9)
        assert not np.any(vec[:,:,:,0]>vec[:,:,:,1])
        segs_ds=read(root/'SEGMENTS.json')
        assert len(segs_ds)==24
        keys={}
        for s in segs_ds:
            assert sum(s['hist'])==s['n']==audit['n']
            keys[s['bits'],s['key'],s['select_fp32']]=s
            segs.append(dict(dataset=ds,**{k:v for k,v in s.items() if k!='hist'}))
        for j,r in enumerate(records):
            name=r['spec'];fp=int(r['p'][1])
            assert abs(np.mean(err[j]**2)**.5-r['rmse'])<1e-12
            assert r['resident']==sum(audit['inventory'].values())
            raw[ds,name]=r
            md=keys[8,r['m'],fp];far=keys[4,r['f'],fp]
            high=np.argsort(err[j],kind='stable')[-n//10:]
            for a,(tc,R,target) in enumerate(POINTS[ds]):
                h,cov,same,same_r,flip,bsame,br,bflip,bonus=vec[j,a].T
                ref=vec[0,a,:,0]
                delta=ref-h
                lo,hi=ci(delta)
                loss=int(delta.sum())
                hits=int(h.sum())
                assert h.max()<=10 and (same_r<=R).all() and (br<=R).all()
                if not j:assert hits==read(root/'B0_AUDIT.json')['points'][a]['hits'] and not flip.any() and (same_r==R).all()
                goal=target is None or hits>=round(target*n*10)
                status='FAIL' if not goal or loss*200>n else 'STRICT' if loss*500<=n else 'LOOSE'
                if target is None:status='PRESSURE'
                pts=dict(dataset=ds,spec=name,top_c=tc,R=R,local_k=read(root/'B0_AUDIT.json')['points'][a]['lk'],queries=n,target=target,
                        status=status,hits=hits,recall=hits/(10*n),net_lost=loss,loss_pp=loss*10/n,lo95=lo,hi95=hi,
                        ci_strict=hi<=.02,ci_loose=hi<=.05,absolute_ok=goal,coverage=cov.mean()/10,
                        overlap_R=same_r.mean()/R,overlap_10=same.mean()/10,changed_order=flip.mean(),
                        duplicate_boundary_bonus=int(bonus.sum()),tie_diagnostic=(hits+bonus.sum())/(10*n),
                        improved=int((delta<0).sum()),worse=int((delta>0).sum()),same=int((delta==0).sum()),
                        lost_hist=json.dumps({int(k):int(v) for k,v in sorted(Counter(delta).items())}),
                        high_error_flip=flip[high].mean(),rest_flip=(flip.sum()-flip[high].sum())/(n-len(high)),
                        rmse=r['rmse'],rmse_pct=100*(r['rmse']/records[0]['rmse']-1),total_rmse=r['total_rmse'],
                        resident=r['resident'],work=DIMS[ds][1]*COUNT[r['m']]+DIMS[ds][2]*COUNT[r['f']],
                        effective_work=DIMS[ds][1]*md['mean_count']+DIMS[ds][2]*far['mean_count'],
                        changed_mid=md['changed_fraction'],changed_far=far['changed_fraction'])
                points.append(pts)
                if r['p'].endswith('1'):
                    assert records[j-1]['spec']==name[:-1]+'0'
                    de=vec[j-1,a,:,0]-h
                    betas.append(dict(dataset=ds,spec=name,top_c=tc,R=R,target=target,loss_pp=de.mean()*10,
                        delta_rmse=r['rmse']-records[j-1]['rmse'],overlap_R=br.mean()/R,overlap_10=bsame.mean()/10,
                        flip=bflip.mean(),**r['beta_only']))
    assert len(points)==1512
    csv_write(OUT/'RESULTS.csv',points)
    csv_write(OUT/'BETA_EFFECTS.csv',betas)
    csv_write(OUT/'SEGMENT_STATS.csv',segs)
    return points,betas,segs

def summarize(points,datasets):
    result=[]
    sub=[p for p in points if p['dataset'] in datasets and p['target'] is not None]
    for name in NAMES:
        group=[p for p in sub if p['spec']==name]
        m,f,prec=name.split('_')
        assert len(group)==sum(len(POINTS[x])-1 for x in datasets)
        states=set(p['status'] for p in group)
        status='FAIL' if 'FAIL' in states else 'LOOSE' if 'LOOSE' in states else 'STRICT'
        worst=max(group,key=lambda p:p['loss_pp'])
        result.append(dict(spec=name,status=status,n8=COUNT[m],n4=COUNT[f],total=COUNT[m]+COUNT[f],precision=prec,
            worst_loss=worst['loss_pp'],worst_ds=worst['dataset'],worst_tc=worst['top_c'],
            worst_rmse_pct=max(p['rmse_pct'] for p in group),worst_upper=max(p['hi95'] for p in group),
            fails=' '.join(f"{p['dataset']}@{p['top_c']}" for p in group if p['status']=='FAIL'),
            missed_targets=sum(not p['absolute_ok'] for p in group)))
    return sorted(result,key=lambda r:(r['total'],r['precision']!='P11',r['worst_loss'],r['worst_rmse_pct'],NAMES.index(r['spec'])))

def pick(s,status='STRICT',p=None):
    return next((x['spec'] for x in s if x['status']==status and (not p or p==x['precision'])),None)

def select(points):
    table=summarize(points,DATASETS)
    csv_write(OUT/'GRID_SUMMARY.csv',table)
    cv=[]
    for d in DATASETS:
        choice=pick(summarize(points,[x for x in DATASETS if x!=d]))
        val=summarize(points,[d])
        cv.append(dict(held_out=d,local_best=pick(val),**next(v for v in val if v['spec']==choice)))
    csv_write(OUT/'LODO.csv',cv)
    rec=dict(baseline=B0,simplest=pick(table),fp32=pick(table,p='P11'),loose=pick(table,'LOOSE'),fallback=B0,
             lock=sha(OUT/'EXPERIMENT_LOCK.json'),development_only=True,needs_independent_validation=True,
             layout='FP16 head, linear uint8 mid, uint4 even low / odd high far, FP32 LS scales, cluster-stable order',
             formula='u=clamp(floor(x/(2*T/2^b))+2^(b-1)), divisor 1 if zero. w=u-(2^b-1)/2. scale=float(dot(x,w)/dot(w,w)).',
             bias='v=c dot r - (c P_head) dot head; bh=half(v); bt=half((v-mid_cross)-far_cross); bd=half(float(bt)-float(bh)). Each cross uses stored scale times dot(c P_segment,w). GIST stores bh,bt with mode 2, others bh,bd with mode 0.',
             format='See EXPERIMENT_LOCK for exact rho/alpha, PROTOCOL for rounding and tie priority.')
    rec.update(regression_sha=sha(OUT/'REGRESSION_VECTORS.json'),rho=RHO,grid_indices=GRIDS,rms=RMS,
        CF='First grid[CF], then original coarse winner plus offsets -2,-1,+1,+2 where valid. Compare jointly, lower global index wins ties.',
        P11='FP32 statistics, selection, LS and bias, no TF32, stored FP16 biases. FP16 input head / FP32 accumulation.',
        fallback_precision='FP32 max and candidate generation, FP64 score, LS and bias accumulation. Stored FP32 scale and FP16 biases.',
        validation='All absolute targets and strict point estimates required. Pointwise CI support separate.',
        primary_points={k:[v for v in vs if v[-1] is not None] for k,vs in POINTS.items()})
    dump(OUT/'RECOMMENDED_SPEC.json',rec)
    (OUT/'RECOMMENDED_SPEC.sha256').write_text(sha(OUT/'RECOMMENDED_SPEC.json')+'\n')
    return table,cv,rec

if __name__=='__main__':
    pts,betas,segs=gather()
    table,cv,rec=select(pts)
    print(rec,Counter(t['status'] for t in table))
