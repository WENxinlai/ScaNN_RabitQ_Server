from .common import *
def summarize(xs):
    a=np.asarray(xs)
    assert a.size and np.isfinite(a).all() and a.min()>0
    low,mid,high=np.percentile(a,[25,50,75])
    return dict(median=mid,q1=low,q3=high,iqr=high-low)
def paired(x,y):
    x,y=np.asarray(x),np.asarray(y)
    assert x.shape==y.shape
    # Ratio of medians. Reuse the same paired slot indices on both sides.
    idx=np.random.default_rng(100).integers(0,len(x),(2000,len(x)))
    a=np.median(x[idx],axis=1)/np.median(y[idx],axis=1)
    lo,hi=np.percentile(a,[2.5,97.5])
    return dict(ratio=np.median(x)/np.median(y),lo=lo,hi=hi,median_pair=np.median(x/y))
def aggregate():
    w=locked('WINNER')['winner']
    raw=[];online=[];summ=[];ratios=[];qps=[];qs=[];peaks=[];prof=[];timelines=[];kernels=[];fields=[];quality=[];sel=[]
    for d in DATASETS:
        root=OUT/d
        device=read(root/'DEVICE.json')['uuid']
        sel+=read(root/'SELECTION.json')
        diff=read(root/'DIFFS.json')
        for v,fs in diff.items():
            fields.extend(dict(dataset=d,version=v,field=k,**t) for k,t in fs.items())
        new=rows(root/'QUALITY.csv')
        for r in new:
            if r['version']!='V0':continue
            t=next(x for x in new if x['version']=='V1' and x['top_c']==r['top_c'])
            for k in ['overlap10','overlapR','rank_changed']:r['v1_'+k]=t['v0_'+k]
            r.update(v1_lost=-int(t['v0_lost']),v1_loss_pp=-float(t['v0_loss_pp']),v1_worse=t['v0_better'],v1_better=t['v0_worse'],
                     v1_lo95=-float(t['v0_hi95']),v1_hi95=-float(t['v0_lo95']),v1_ci_strict=-float(t['v0_lo95'])<=.02)
        quality+=new
        a=read(root/'FORMAL.json')
        raw+=a
        assert all(r['uuid']==device for r in a)
        for win in ['A','B','C','D0']:
            versions=VERS+['cuVS'] if win in ['A','B'] else (list(dict.fromkeys(['V0','V1','V5S',w,'cuVS'])) if win=='C' else ['V5S','cuVS'])
            samples={}
            for v in versions:
                z=sorted([x for x in a if x['version']==v and x['window']==win],key=lambda r:r['trial'])
                assert [x['trial'] for x in z]==list(range(-1,5))
                assert all(x['order']==(versions[::-1] if x['trial']%2 else versions).index(v) for x in z)
                samples[v]=[t['seconds'] for t in z[1:]]
                summ.append(dict(dataset=d,window=win,version=v,resident_mib=z[0]['resident_bytes']/2**20,**summarize(samples[v])))
            for u,v in itertools.permutations(versions,2):
                ratios.append(dict(dataset=d,window=win,numerator=u,denominator=v,
                                   saved=np.median(samples[u])-np.median(samples[v]),**paired(samples[u],samples[v])))
        q=read(root/'ONLINE.json')
        online+=q
        assert all(r['uuid']==device for r in q)
        for tc,R,target in POINTS[d][:-1]:
            values={}
            for v in ['V0','V1',w]:
                g=sorted([r for r in q if r['top_c']==tc and r['version']==v],key=lambda r:(r['round'],-r['direction']))
                assert [(r['round'],r['direction']) for r in g]==list(itertools.product(range(5),[1,-1]))
                assert all(abs(r['mean']-np.mean([r['t0'],r['t1'],r['t2']]))<1e-12 for r in g)
                values[v]=np.array([r['mean'] for r in g])
                qps.append(dict(dataset=d,top_c=tc,R=R,target=target,version=v,recall=g[0]['hits']/(10*g[0]['n']),**summarize(values[v]),qps=g[0]['n']/np.median(values[v])))
            for ref in ['V0','V1']:
                ci=paired(values[ref],values[w])
                qs.append(dict(dataset=d,top_c=tc,R=R,ref=ref,version=w,**ci,
                     judgment='REGRESSION' if ci['hi']<1 else ('FASTER' if ci['lo']>1 else 'INCONCLUSIVE')))
        for win in 'ABC':
            for r in read(root/f'PROFILE_{win}.json'):
                md=dict(dataset=d,window=win,version=r['version'])
                peaks.append(dict(**md,**r['mem'],resident=r['resident_bytes']))
                for s in r['stages']:
                    prof.append(dict(**md,**s,wall=r['seconds'],pct=100*s['gpu_event_s']/r['seconds']))
        for p in root.glob('TRACE_*.json'):
            x=read(p)
            timelines+=x['summary']
            kernels+=sorted(x['kernels'],key=lambda r:-r['total_s'])[:20]
    for f,z in zip(['BUILD_RAW','BUILD_SUMMARY','BUILD_RATIOS','QUERY_RAW','QUERY_SUMMARY','QUERY_RATIOS','QUALITY','MEMORY','STAGES','TIMELINE','KERNELS','DIFFERENCES','SELECTION_RAW'],
                  [raw,summ,ratios,online,qps,qs,quality,peaks,prof,timelines,kernels,fields,sel]):
        csv_write(OUT/(f+'.csv'),z)
    return w,summ,ratios,qps,qs,quality,peaks,prof,timelines
if __name__=='__main__':aggregate()
