from .formal import *
from . import formal
from baseline.stpq.p6_3bc_fused.aggregate import paired
def key(x):return (tuple(x['s']),x['C'],x['R'])
def curve(ds):
    rows={}
    for f in sorted((OUT/ds/'curve').glob('*.json')):
        a=read(f)
        for x in a['points']:
            x.update(bytes=sum(a['inventory'].values()),rmse=a['rmse'])
            rows[key(x)]=x
    return rows
def plan(ds):
    rows=curve(ds);inp=locked(ds+'/BASE');planned=set();requests=[];p5=read(OUT/ds/'PROBE.json')[0]
    for pct,dec in locked('SELECTOR_LOCK')['choices'][ds].items():
        cap=inp['meta']['cap_bytes']*int(pct)//100;goals=inp['targets']
        ss={p[0] for p,x in rows.items() if p[0] and x['bytes']<=cap}
        def best(s,g):
            return max((p for p in rows if p[0]==s and rows[p]['recall']>=g),key=lambda p:rows[p]['qps'],default=None)
        mx={g:max((rows[p]['qps'] for s in ss if (p:=best(s,g))),default=None) for g in goals}
        def criterion(s):
            return (-min(rows[best(s,g)]['qps']/mx[g] for g in goals),resident(inp['meta'],s),s)
        ref=min((s for s in ss if all(best(s,g) for g in goals)),key=criterion,default=None)
        for g in goals:
            s=tuple(dec['s'] or [])
            p5s=tuple((p5['picks'][pct] or {}).get('dims',[]))
            points=dict(direct=next((key(x) for x in dec['points'] if x['target']==g),None),sweep=best(s,g) if s else None,reference=best(ref,g) if ref else None,cuVS=best((),g),p5=best(p5s,g) if p5s else None)
            planned.update(k for k in points.values() if k)
            requests.append(dict(budget=int(pct),target=g,upper=mx[g],**points))
    seal(ds+'/RETEST',dict(points=sorted(planned),requests=requests,lock=sha(OUT/'SELECTOR_LOCK.json'),time=time.time()))
def native_observation(c,q,gt,p,indexes,times):
    if p[0]:return record(c,q,gt,p,indexes,times)
    s,tc,r=p
    torch.cuda.reset_peak_memory_stats();start=torch.cuda.memory_allocated()
    hits=[];hashes=[]
    for _ in range(3):
        ids=query(c,indexes[s],q,tc,r)
        assert ((ids>=0)&(ids<c.n)).all()
        hits.append(v.overlap(ids,gt[:,:10]).cpu().numpy().astype('u1'))
        hashes.append(ah(ids.cpu().numpy()))
    peak=torch.cuda.max_memory_allocated()-start
    m=stats(np.mean(times,1))
    return dict(s=s,C=tc,R=0,L=None,batch=len(q),recall=int(hits[0].sum())/(len(q)*10),qps=len(q)/m['median'],**m,torch_query_extra=peak,raw=times,repeat_hits=[int(h.sum()) for h in hits],id_hash=hashes,repeat_changed=[int((h!=hits[0]).sum()) for h in hits]),hits[0]
def run_pair(ds):
    check();dest=OUT/ds
    if not (dest/'formal.done').exists():
        formal.record=native_observation
        formal.run(ds)
        assert (dest/'formal.done').exists()
    if not (dest/'RETEST.json').exists():plan(ds)
    p=locked(ds+'/RETEST')
    pts=[(tuple(s),t,r) for s,t,r in p['points']]
    c=base(ds,False);q,gt=test(ds)
    api.extension('fp16')
    indexes={s:make(c,s)[0] for s in sorted({x[0] for x in pts})}
    try:
        times=timing(c,q,pts,indexes)
        rows=[];counts=[]
        for k in pts:
            z,h=native_observation(c,q,gt,k,indexes,times[k]);rows.append(z);counts.append(h)
        np.savez_compressed(CACHE/ds/'paired_hits.npz',hits=np.stack(counts))
        dump(dest/'PAIRED.json',dict(uuid=check(),points=rows,hits_hash=ah(np.stack(counts)),time=time.time()))
        dump(dest/'pair.done',dict(time=time.time()))
    finally:
        if () in indexes:indexes[()].close()
def analyze(ds):
    plan=locked(ds+'/RETEST');pool=curve(ds);data=read(OUT/ds/'PAIRED.json')
    hits=np.load(CACHE/ds/'paired_hits.npz')['hits'];assert ah(hits)==data['hits_hash']
    rows={key(x):dict(**x,j=j) for j,x in enumerate(data['points'])}
    def ci(k,b,out,prefix):
        if k and b and rows[k]['recall']>=g and rows[b]['recall']>=g:
            speed=paired(np.mean(rows[b]['raw'],1),np.mean(rows[k]['raw'],1))
            v=(hits[rows[k]['j']].astype(float)-hits[rows[b]['j']])*10
            rng=np.random.default_rng(100)
            delta=np.concatenate([v[rng.integers(0,len(v),(100,len(v)))].mean(1) for _ in range(20)])
            out.update({prefix+'_'+z:y for z,y in dict(**speed,delta_pp=v.mean(),delta_lo=np.percentile(delta,2.5),delta_hi=np.percentile(delta,97.5)).items()})
    report=[]
    for req in plan['requests']:
        g=req['target']
        def ptr(k):
            t=req[k];return (tuple(t[0]),*t[1:]) if t else None
        for name0 in ['direct','sweep','reference','cuVS','p5']:
            k=ptr(name0);ref=ptr('reference');cv=ptr('cuVS')
            line=dict(dataset=ds,budget=req['budget'],target=g,method=name0,upper=req['upper'])
            if k:
                x=rows[k];line.update(s=k[0],C=k[1],R=k[2],bytes=pool[k]['bytes'],bits=config(k[0])['average_bits'] if k[0] else 8,rmse=pool[k]['rmse'],grid_qps=pool[k]['qps'],**{a:x.get(a) for a in ['recall','qps','scans','U','A','S']})
                ci(k,ref,line,'ret');ci(k,cv,line,'speed')
            line['status']=('REJECT' if not ptr('direct') else 'UNREACHABLE') if k is None else 'RECALL_FAIL' if x['recall']<g else 'NO_REFERENCE' if 'ret_ratio' not in line else 'PASS' if line['ret_ratio']>=.90 else 'SPEED_FAIL'
            report.append(line)
    return report
if __name__=='__main__':run_pair(sys.argv[1])
