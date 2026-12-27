"""Run in a new process only after sealing all selection decisions."""
import ast, itertools
from .engine import *
from baseline.stpq.p7_auto_split import formal as f, pair
from baseline.stpq.p7_6_budget.formal import best, reference
from baseline.stpq.fixed_cuvs_partition.ours import route

def inputs(d):
    sel=locked('SELECTOR_LOCK')
    assert time.time()>sel['time']
    cfg,_=prepare(d)
    i=cfg['input'];x,_=base(d,i,False)
    assert (previous.p7.OUT/d/'TEST_READ.json').is_file()
    q,g=f.test(d)
    rec=read(previous.p7.OUT/d/'TEST_READ.json')
    assert rec['top100'] in (selector.digest(g),selector.digest(g.int()))
    if not (OUT/d/'TEST.json').exists():
        seal(d+'/TEST',dict(time=time.time(),lock=sha(OUT/'SELECTOR_LOCK.json'),query=selector.digest(q),gt=rec['top100'],batch=len(q)))
    return i,x,q,g,sel['decisions'][d]

def restore(d,x,i,j):
    b=locked(d+f'/BUILD_{j}')
    row=next(r for r in b['rows'] if r['path']=='F')
    state=CACHE/d/row['state']
    assert sha(state)==row['state_hash']
    with np.load(state) as s:
        c=a.init(a.Context(x,a.gpu(s['centers']),a.gpu(s['labels']).long(),a.gpu(s['p'])),i);c.ev=s['ev']
    assert selector.digest(c.originals)==row['originals']
    return c,row

def native_context(d,x,i):
    state=CACHE/d/'N.npz'
    assert sha(state)==locked(d+'/NATIVE')['sha']
    with np.load(state) as s:
        l=torch.zeros(len(x),device='cuda',dtype=torch.long)
        l[maps(x)[0]]=a.gpu(s['labels']).long()
        return a.init(a.Context(x,a.gpu(s['centers']),l),i)

def metrics(c,q,g):
    sizes=c.offsets.diff();weights=c.ev
    energy=0.
    for ids in c.mapping.split(16384):
        energy+=float((c.x[ids]-c.c[c.labels[ids]]).square().sum(1).double().sum())
    norms=c.c.norm(dim=1)
    summary=dict(empty=int((sizes==0).sum()),sizes=np.percentile(sizes.cpu().numpy(),[0,25,50,75,90,99,100]),
        cv=float(sizes.float().std(unbiased=False)/sizes.float().mean()),residual=energy/len(c.mapping),
        norm_range=[float(norms.min()),float(norms.max())],E1=np.cumsum(weights)/weights.sum(),
        E2=np.cumsum(weights**2)/sum(weights**2))
    rows=[];arrays={}
    for tc in TCS:
        cl=route(c.c,c.c.square().sum(1),q,tc)[0]
        count=sizes[cl];scans=count.sum(1);usage=cl.flatten().bincount(minlength=2000)
        m=(cl[:,None,:]==c.labels[g[:,:10],None]).any(2)
        if tc==2000:assert m.all() and (scans==len(c.mapping)).all()
        eff=count.clamp_max(c.inp['L']).sum(1)
        rows.append(dict(C=tc,active=int((usage>0).sum()),reuse=len(q)*tc/int((usage>0).sum()),
                         scans=float(scans.double().mean()),local=float(eff.double().mean()),U=float(m.sum())/(10*len(q))))
        arrays[f'list_{tc}']=cl.short().cpu().numpy()
        arrays[f'rows_{tc}']=scans.cpu().numpy()
        arrays[f'local_{tc}']=eff.cpu().numpy()
        arrays[f'hits_{tc}']=m.sum(1).byte().cpu().numpy()
    arrays['sizes']=sizes.cpu().numpy()
    return dict(**summary,rows=rows),arrays

def diagnostics(d,tag,c,q,g):
    name=d+'/ROUTE_'+tag
    if (OUT/(name+'.json')).exists():return
    data,arrays=metrics(c,q,g)
    dst=CACHE/(name+'.npz');np.savez_compressed(dst,**arrays)
    seal(name,dict(**data,state_hash=sha(dst),file=str(dst)))

def point_key(row):
    return tuple(row['s']),row['C'],row['R']

def details(c,idx,q,g,tc,r):
    if not r:return {}
    ids,_,extra=a.api.search(idx,q,tc,r,c.inp['L'],c.inp['mode'],diagnose=True)
    timing=extra['ms']
    if c.inp['mode']==2:
        strict=f.v.overlap(ids,g[:,:10])
        ties=(c.x[g[:,9]]==c.x[g[:,10]]).all(1)
        timing['boundary_duplicate_q']=int(ties.sum())
        timing['boundary_strict_missed']=int((10-strict[ties]).sum())
    return timing

def run_points(d,sub,ctx,q,g,items,proof=None,paired=False):
    """An item is (partition key, shape, C, R). Keep partition identity even for equal shapes."""
    name=d+'/'+sub
    if (OUT/(name+'.json')).exists():
        data=locked(name)
        assert [(x['partition'],*point_key(x)) for x in data['rows']]==items
        return data
    check();gc.collect();torch.cuda.empty_cache()
    idxs={};inv={};errors={};rows=[];hits=[];times={k:[] for k in items}
    try:
        for part,s in dict.fromkeys(k[:2] for k in items):
            c=ctx[part];idx,m=f.make(c,s);idxs[part,s]=idx
            key=part+'_'+f.name(s);inv[key]=m
            if proof and (part,s) in proof:assert fingerprint(idx)==proof[part,s]
            if s and not paired:errors[key]=f.rmse(c,s,idx,q,g)
        start=sync_time()
        for _ in range(5):
            for order in (items,items[::-1]):
                check()
                for k in order:
                    part,s,tc,r=k;c=ctx[part];idx=idxs[part,s]
                    for _ in range(2):ids=f.query(c,idx,q,tc,r)
                    slot=[]
                    for _ in range(3):
                        t=sync_time();ids=f.query(c,idx,q,tc,r);slot.append(sync_time()-t)
                    times[k].append(slot)
                check()
        elapsed=sync_time()-start
        for k in items:
            part,s,tc,r=k;c=ctx[part];idx=idxs[part,s]
            row,h=pair.native_observation(c,q,g,k[1:],{s:idx},times[k])
            key=part+'_'+f.name(s)
            row.update(partition=part,bytes=sum(inv[key].values()),rmse=errors.get(key),hit_total=int(h.sum()))
            if paired:row['event_ms']=details(c,idx,q,g,tc,r)
            rows.append(row);hits.append(h)
        if items:
            file=CACHE/(name+'.npz');file.parent.mkdir(exist_ok=True,parents=True)
            np.savez_compressed(file,hits=np.stack(hits))
        seal(name,dict(uuid=check(),time=time.time(),timing_s=elapsed,rows=rows,inventory=inv,
                       hits_hash=ah(np.stack(hits)) if hits else None))
        print(d,sub,len(items),round(elapsed,2),flush=True)
        return locked(name)
    finally:
        for (_,s),idx in idxs.items():
            if not s:idx.close()

def curve(d,tag,ctx,q,g,part,s,pts,proof=None):
    if not s and part!='N':return {}
    items=[(part,tuple(s),tc,r) for tc,r in pts]
    data=run_points(d,tag,ctx,q,g,items,proof)
    return {point_key(x):x for x in data['rows']}

def history(d,s):
    rows={}
    for x in previous.table(P76/'GRID.csv'):
        if x['dataset']==d and x['s'] and ast.literal_eval(x['s'])==list(s):
            z={k:float(x[k]) for k in ('recall','qps','median','q25','q75','scans','U','A','S','rmse','bytes') if x.get(k)}
            z.update(s=list(s),C=int(x['C']),R=int(x['R']),source=x['source'],partition='Q')
            rows[point_key(z)]=z
    return rows

def key_item(part,k):
    return (part,*k) if k else None

def retest(d,tag,ctx,q,g,rows,proof):
    name=d+'/'+tag+'_PLAN'
    if not (OUT/(name+'.json')).exists():seal(name,dict(time=time.time(),rows=rows))
    assert locked(name)['rows']==json.loads(json.dumps(rows))
    items=sorted({v for row in rows for v in row['points'].values() if v})
    return run_points(d,tag+'_PAIRED',ctx,q,g,items,proof,True)

def frozen(d,x,i,q,g,dec):
    c,row=restore(d,x,i,1)
    ctx=dict(F=c,Q=original(x,i),N=native_context(d,x,i))
    for part in ('F','Q'):diagnostics(d,part,ctx[part],q,g)
    shapes={k:tuple(dec[k] or ()) for k in 'QSF'}
    proof={('Q',shapes['Q']):locked(d+'/REPRODUCTION')['hashes']}
    if shapes['F']:proof['F',shapes['F']]=row['hashes']
    pool=history(d,shapes['Q'])
    assert {(k[1],k[2]) for k in pool}==set(points(i))
    if not (OUT/d/'Q_HISTORY.json').exists():seal(d+'/Q_HISTORY',dict(rows=list(pool.values()),sha=sha(P76/'GRID.csv')))
    pools={'Q':pool,'N':curve(d,'N_GRID',ctx,q,g,'N',(),[(t,0) for t in TCS])}
    for k in 'FS':
        s=shapes[k]
        pools[k]=pools['F'] if k=='S' and s==shapes['F'] else curve(d,k+'_GRID',ctx,q,g,'F',s,points(i),proof)
    rows=[]
    for goal in i['targets']:
        pts={k:key_item('F' if k=='S' else k,best(pools[k],shapes.get(k,()),goal)) for k in 'NQSF'}
        rows.append(dict(target=goal,points=pts))
    retest(d,'MAIN',ctx,q,g,rows,proof)
    return rows,pools['F']

def neighborhood(d,i,rows):
    known=set()
    for goal in rows:
        for p in goal['points'].values():
            if p and p[-1]:known.add(tuple(p[-2:]))
    for r in previous.lock75(d+'/RETEST')['requests']:
        for k in ('reference','V2'):
            v=r['points'][k]
            if v:known.add(tuple(v[-2:]))
    return [(c,r) for c,r in points(i) if any(r==v and abs(TCS.index(c)-TCS.index(u))<=1 for u,v in known)]

def fresh(d,x,i,q,g,dec,rows,first):
    near=neighborhood(d,i,rows)
    for state in dec['states']:
        j=state['trial'];tag=f'R{j}'
        c,row=restore(d,x,i,j);ctx={'F':c};pool={}
        shapes={k:tuple(state[k] or ()) for k in ('F','B','reference')}
        proof={('F',shapes['F']):row['hashes']} if shapes['F'] else {}
        unique=sorted(set(shapes.values())-{()})
        for s in unique:
            if j==1 and s==shapes['F']:pool.update(first);continue
            if j==1 and s==tuple(dec['S'] or ()):
                pool.update({point_key(r):r for r in locked(d+'/S_GRID')['rows']});continue
            pool.update(curve(d,tag+'/'+f.name(s),ctx,q,g,'F',s,near,proof))
        def choose():
            return reference(pool,i['targets'],i['meta']['cap_bytes']*6//5)[0]
        ref=choose()
        def expand():
            if not ref:return True
            for s,goal in itertools.product(unique,i['targets']):
                k=best(pool,s,goal)
                if not k or pool[k]['qps']<.95*pool[best(pool,ref,goal)]['qps']:return True
            return False
        if expand():
            for s in unique:
                missing=[(t,r) for t,r in points(i) if (s,t,r) not in pool]
                if missing:pool.update(curve(d,tag+'/'+f.name(s)+'_more',ctx,q,g,'F',s,missing,proof))
            ref=choose()
        requests=[]
        for goal in i['targets']:
            pts={k:key_item('F',best(pool,s,goal)) for k,s in shapes.items()}
            pts['paired_ref']=key_item('F',best(pool,ref,goal)) if ref else None
            requests.append(dict(target=goal,points=pts,full=len(pool)==len(unique)*len(points(i)),
                                 shapes=shapes,ref=ref,count=len(pool),max_F=max((v['recall'] for k,v in pool.items() if k[0]==shapes['F']),default=None)))
        retest(d,tag,ctx,q,g,requests,proof)
        del c,ctx,pool

def main(d):
    i,x,q,g,dec=inputs(d)
    if d=="DBPEDIA":
        for filename,tensor in [("queries",q),("base",x)]:
            path=CACHE/d/(filename+".npy")
            if not path.exists():np.save(path,tensor.cpu().numpy())
    rows,first=frozen(d,x,i,q,g,dec)
    fresh(d,x,i,q,g,dec,rows,first)

if __name__=='__main__':main(sys.argv[1])
