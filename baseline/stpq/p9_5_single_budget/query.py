"""Post-lock full-batch evaluator. No point discovery or model fitting."""
from .common import *
from .build import ctx,identity,stream,w,a,torch,digest,gc
from .seal import check
from baseline.stpq.p7_auto_split import formal as f
from baseline.stpq.p8_system.tables import matched
from baseline.stpq.p7_auto_split.pair import native_observation

def restore(x,i,file,r):
    assert sha(file)==r['state_hash']
    c=ctx(x,i,file)
    assert all(v==r[k] for k,v in identity(c).items())
    return c

def score_ids(index,c,q,g,tc,r):
    ids=smq.search(index,q,tc,r,L=c.inp['L'],mode=c.inp['mode'])
    assert ids.shape==(len(q),10) and ((ids>=0)&(ids<c.n)).all()
    h=f.v.overlap(ids,g[:,:10]).byte().cpu().numpy()
    return digest(ids),h

def timing(c,q,g,idx,s,pts,with_n):
    indices={s:idx}
    if with_n:indices[()]=a.native.Native(c.x[c.mapping])
    try:
        keys=sorted({(s,tc,r) for _,tc,r,n in pts}|({((),n,0) for _,tc,r,n in pts} if with_n else set()))
        raw=f.timing(c,q,keys,indices)
        obs={};results=[]
        for k in keys:
            row,h=native_observation(c,q,g,k,indices,raw[k])
            if k[0]:row['id_hash']=digest(f.query(c,idx,q,k[1],k[2]))
            obs[k]=row,h
        for goal,tc,r,n in pts:
            u=obs[s,tc,r]
            v=obs[(),n,0] if with_n else None
            passed=u[0]['recall']>=goal
            ci=matched(u,v) if passed and v and v[0]['recall']>=goal else {}
            results.append(dict(target=goal,C=tc,R=r,L=c.inp['L'],N_C=n if with_n else None,
                recall=u[0]['recall'],qps=u[0]['qps'],N_recall=v[0]['recall'] if v else None,
                N_qps=v[0]['qps'] if v else None,passed=passed,**ci))
        return dict(results=results,raw=[dict(**row,hits=h.tolist()) for row,h in obs.values()])
    finally:
        if with_n:indices[()].close()

def quant(d,c,idx,s,q,g):
    raw=read(P9/d/'SMQ.json')
    lock=read(P9/'LOCK.json')['inputs'][d]
    manifest={row['path']:row['sha256'] for row in table(P9/'SOURCE_MANIFEST.csv')}
    for name in ['p9_quant_baselines/accuracy.py','p7_auto_split/engine.py','p6_3bc_fused/backend.py']:
        p=CODE.parent/name
        assert sha(p)==manifest[str(p)]
    same=w.fingerprint(idx)==lock['hashes'] and list(s)==lock['s'] and all(
        identity(c)[k]==lock[k] for k in ('centers','labels','originals','pca'))
    v=f.rmse(c,s,idx,q,g)
    delta=abs(v-raw['errors']['near100']['rmse'])
    if same and delta<1e-6:
        return dict(reuse=True,top100_check=v,abs_diff=delta)
    # Re-execute the archived SMQ metric function with its output isolated.
    sys.path.insert(0,str(CODE.parent/'p9_quant_baselines'))
    os.environ['T']=str(CACHE)
    import accuracy as metric
    saved={}
    metric.save=lambda name,**kv:saved.update(kv)
    metric.dataset=d
    cl=a.api.route(c.c,c.c.square().sum(1),q,64)[0]
    routed=((c.labels[g[:,:10],None]==cl[:,None,:]).any(2)|(c.inverse[g[:,:10]]<0)).cpu().numpy()
    u,b=metric.pairs(len(q),c.n)
    qi=torch.cat([a.gpu(u),torch.arange(len(q),device='cuda').repeat_interleave(100)])
    db=torch.cat([a.gpu(b),g.flatten()])
    truth=torch.cat([(q[j]*c.x[k]).sum(1) for j,k in zip(qi.split(4096),db.split(4096))])
    metric.score(c,dict(s=s,hashes=w.fingerprint(idx)),'SMQ',q,g,cl,routed,qi,db,truth)
    return dict(reuse=False,top100_check=v,abs_diff=delta,fresh=saved)

def compare(d,j,x,i,q,g,pts):
    key=f'{d}/QUERY_{j}'
    if ready(key):return
    rec=locked(f'{d}/P_{j}')
    oldrow=hist(d,j);s0=tuple(oldrow['s'])
    eq=locked(f'{d}/EQ_{j}')
    c0=restore(x,i,old.CACHE/d/oldrow['state'],oldrow)
    oldidx=a.encode(c0,s0)
    assert w.fingerprint(oldidx)==oldrow['hashes']
    paired=old.locked(d+f'/T{j}_PAIRED')
    with np.load(old.CACHE/d/f'T{j}_PAIRED.npz') as z:hits=z['hits']
    assert ah(hits)==paired['hits_hash']
    ident=[]
    for goal,tc,r,n in pts:
        k=next(jj for jj,row in enumerate(paired['rows']) if (tuple(row['s']),row['C'],row['R'])==(s0,tc,r))
        h0,h=score_ids(oldidx,c0,q,g,tc,r)
        ident.append(dict(target=goal,C=tc,R=r,old_rebuilt=h0,archive_hits=bool(np.array_equal(h,hits[k]))))
    del oldidx
    s1=tuple(eq['new']['decision']['s'] or ())
    if s1:
        baseline=a.encode(c0,s1)
        assert w.fingerprint(baseline)==eq['fields']
        for z in ident:
            z['new_snapshot']=score_ids(baseline,c0,q,g,z['C'],z['R'])[0]
        del baseline
    del c0
    res={}
    if rec['ready']:
        c=restore(x,i,CACHE/d/rec['state'],rec)
        s=tuple(rec['s']);idx=a.encode(c,s)
        assert w.fingerprint(idx)==rec['hashes']
        for z in ident:z['fresh']=score_ids(idx,c,q,g,z['C'],z['R'])[0]
        if j==1 or rec['hashes']!=oldrow['hashes']:
            res=timing(c,q,g,idx,s,pts,j==1)
        if j==1:res['quant']=quant(d,c,idx,s,q,g)
    w.check()
    seal(key,dict(ids=ident,**res))
    print(d,j,[v['old_rebuilt']==v.get('fresh') for v in ident],res.get('results',[]),flush=True)

def diag(d,x,i,q,g,key,rec,pts,file):
    if ready(key):return
    if not rec.get('s'):
        seal(key,dict(status='reject'));return
    c=ctx(x,i,file)
    assert sha(file)==rec['state_hash']
    s=tuple(rec['s']);idx=a.encode(c,s)
    assert w.fingerprint(idx)==rec['hashes']
    if '/DG_' in key:
        measurements=timing(c,q,g,idx,s,pts,False)
        seal(key,dict(status='checked',**measurements))
        print(d,key,measurements['results'],flush=True)
        return
    rows=[]
    for goal,tc,r,n in pts:
        code,h=score_ids(idx,c,q,g,tc,r)
        rows.append(dict(target=goal,C=tc,R=r,id_hash=code,recall=int(h.sum())/(len(q)*10)))
    seal(key,dict(status='checked',results=rows))
    print(d,key,rows,flush=True)

def main(d):
    check()
    if ready(d+'/QUERY_DONE'):return
    start=time.time();uid=w.check()
    assert uid==locked(d+'/BASE_DONE')['uid']
    a.prepare()
    raw,p,hw=cfg(d)
    i=clean(raw)
    x,_=stream.stream(d,raw,False)
    assert (f.OUT/d/'TEST_READ.json').is_file()
    q,g=f.test(d)
    lock=locked('LOCK')
    meta=lock['inputs'][d]['test']
    assert digest(q)==meta['query'] and meta['gt'] in (digest(g),digest(g.int()))
    if d in CORE:
        for j in range(1,6):
            pts=[(float(t['target']),int(t['P_C']),int(t['P_R']),int(t['N_C'] or 0))
              for t in lock['query_points'] if t['dataset']==d and int(t['seed'])==99+j]
            assert [row[0] for row in pts]==i['targets']
            compare(d,j,x,i,q,g,pts)
            if d=='DBPEDIA':
                rec=locked(f'{d}/G_{j}')
                if rec.get('hashes')!=locked(f'{d}/P_{j}')['hashes']:
                    diag(d,x,i,q,g,f'{d}/DG_{j}',rec,pts,CACHE/d/rec['state'])
    else:
        pts=[(goal,tc,r,0) for goal,(tc,r) in zip(i['targets'],lock['laion'])]
        for b in (8,9.75):
            diag(d,x,i,q,g,f'{d}/DH_{b}',locked(f'{d}/H_{b}'),pts,old.CACHE/d/'P_1.npz')
    assert w.check()==uid
    seal(d+'/QUERY_DONE',dict(uid=uid,start=start,end=time.time(),q=digest(q),gt=digest(g),lock=sha(path('SELECTOR_LOCK'))))
if __name__=='__main__':main(sys.argv[1])
