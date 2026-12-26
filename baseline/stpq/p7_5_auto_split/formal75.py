"""Only the evaluator can open formal queries. No changes to a sealed selection."""
from .gpu import *
from baseline.stpq.p7_auto_split import pair as p
from baseline.stpq.p7_auto_split import formal as f
import gc
def testing(d):
    z=lock75('SELECTOR_LOCK');t=time.time();assert t>z['time']
    assert all((OUT/d/f'BUILD_{j}.json').exists() for j in range(6))
    assert (p7.OUT/d/'TEST_READ.json').is_file()
    q,g=f.test(d)
    proof=read(p7.OUT/d/'TEST_READ.json')
    assert ah(g.cpu().numpy())==proof['top100'] or ah(g.int().cpu().numpy())==proof['top100']
    dst=OUT/d/'TEST_READ.json'
    if not dst.exists():dump(dst,dict(time=t,lock=sha(OUT/'SELECTOR_LOCK.json'),query=proof['query'],gt=proof['gt'],top100=proof['top100']))
    return q,g
def measure(c,q,g,items,path,hashes=None,paired=False):
    if path.exists():
        a=read(path)
        assert set(p.key(x) for x in a['points'])==set(items)
        return a
    uuid=check();idxs={};mem={};errors={};counts=[];rows=[]
    gc.collect();torch.cuda.empty_cache()
    for s in sorted(set(k[0] for k in items)):
        i,inv=f.make(c,s);idxs[s]=i;mem[f.name(s)]=inv
        if hashes and s in hashes:
            assert {k:ah(x.cpu().numpy()) for k,x in i.items() if torch.is_tensor(x)}==hashes[s],(s,'fresh state mismatch')
        if not paired:errors[f.name(s)]=f.rmse(c,s,i,q,g) if s else None
    try:
        start=sync_time();times=f.timing(c,q,items,idxs);seconds=sync_time()-start
        for k in items:
            row,h=p.native_observation(c,q,g,k,idxs,times[k])
            row.update(bytes=sum(mem[f.name(k[0])].values()))
            rows.append(row);counts.append(h)
        a=dict(uuid=check(),time=time.time(),timing_s=seconds,points=rows,inventory=mem,rmse=errors,hits_hash=ah(np.stack(counts)))
        file=CACHE/path.relative_to(OUT).with_suffix('.npz')
        file.parent.mkdir(exist_ok=True,parents=True);np.savez_compressed(file,hits=np.stack(counts))
        dump(path,a)
        print(path.name,len(items),round(seconds,2),flush=True)
        return a
    finally:
        if () in idxs:idxs[()].close()
def grid(c,q,g,s,folder,hashes=None):
    points=[(tuple(s),tc,r) for tc in TCS for r in c.inp['R'] if tc*c.inp['L']>=r]
    return measure(c,q,g,points,folder/(f.name(s)+'.json'),hashes)
def best(pool,s,g):
    if s is None:return None
    return max((k for k,x in pool.items() if k[0]==tuple(s) and x['recall']>=g),key=lambda k:(pool[k]['qps'],-k[1],-k[2]),default=None)
def reference(pool,goals,cap):
    valid=sorted(set(k[0] for k,x in pool.items() if k[0] and x['bytes']<=cap))
    costs={s:{g:pool[pt]['qps'] for g in goals if (pt:=best(pool,s,g))} for s in valid}
    bounds={g:max((a[g] for a in costs.values() if g in a),default=None) for g in goals}
    candidates=[s for s,a in costs.items() if len(a)==len(goals)]
    j={s:min(costs[s][g]/bounds[g] for g in goals) for s in candidates}
    ref=min(candidates,key=lambda s:(-j[s],pool[best(pool,s,goals[0])]['bytes'],s),default=None)
    return ref,bounds,j
def getpool(d):
    pool=p.curve(d)
    for path in sorted((OUT/d/'new').glob('*.json')):
        data=read(path)
        for v in data['points']:
            v.update(rmse=data['rmse'][f.name(v['s'])])
            pool[p.key(v)]=v
    return pool
def freeze_points(d,c,pool,sel):
    dest=d+'/RETEST'
    if (OUT/(dest+'.json')).exists():return lock75(dest)
    old=p.curve(d);items=set();rows=[]
    for pct in (100,120):
        goals=c.inp['targets'];cap=c.meta['cap_bytes']*pct//100
        ref,bounds,j=reference(pool,goals,cap)
        orig,upper,_=reference(old,goals,cap)
        dec=sel['choices'][str(pct)]
        hist=p7.locked('SELECTOR_LOCK')['choices'][d][str(pct)]['s']
        shapes0=dict(A=dec['A']['s'],B=dec['B']['s'],main=dec[sel['main']]['s'],p7=hist,original=orig,reference=ref,cuVS=())
        for g in goals:
            pts={m:best(pool,s,g) for m,s in shapes0.items()}
            rows.append(dict(budget=pct,target=g,choices=shapes0,points=pts,upper=bounds[g],old_upper=upper[g]))
            items.update(k for k in pts.values() if k)
    seal(dest,dict(time=time.time(),points=sorted(items),requests=rows))
    return lock75(dest)
def evaluate(d):
    prepare();sel=lock75('SELECTOR_LOCK')
    c=load(d,False);q,g=testing(d)
    old=p.curve(d)
    for s in sel['reference'][d]:
        if not any(k[0]==tuple(s) for k in old):
            grid(c,q,g,s,OUT/d/'new')
    plan=freeze_points(d,c,getpool(d),sel['decisions'][d])
    pts=[(tuple(s),t,r) for s,t,r in plan['points']]
    measure(c,q,g,pts,OUT/d/'PAIRED.json',paired=True)
    # A fixed reference for all five new partitions, selected on the frozen partition.
    ref=next(x['choices']['reference'] for x in plan['requests'] if x['budget']==120)
    backup=next(x['choices']['original'] for x in plan['requests'] if x['budget']==120)
    x=c.x;i=c.inp;del c
    for j in range(1,6):
        a=lock75(d+f'/BUILD_{j}')
        row=next(v for v in a['paths'] if v['way']=='auto')
        state=CACHE/d/f'state_{j}.npz';assert sha(state)==row['state_hash']
        with np.load(state) as z:
            c=init(Context(x,gpu(z['centers']),gpu(z['labels']).long(),gpu(z['p'])),i)
        folder=OUT/d/f'fresh_{j}'
        choices=dict(main=row['s'],p7=row['p7']['s'],reference=ref)
        seen=set();miss=False
        for m,s in choices.items():
            if not s or tuple(s) in seen:continue
            data=grid(c,q,g,s,folder,{tuple(s):row['hashes']} if m=='main' else None)
            if max(v['recall'] for v in data['points'])<max(i['targets']):miss=True
            seen.add(tuple(s))
        if (miss or not row['s']) and backup and tuple(backup) not in seen:
            grid(c,q,g,backup,folder)
        del c
if __name__=='__main__':evaluate(sys.argv[1])
