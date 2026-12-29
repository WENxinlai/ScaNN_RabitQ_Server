"""Base-only construction. Never import the evaluator in this process."""
from .common import *
from baseline.stpq.p8_5_transfer import stream, worker as w
from baseline.stpq.p7_5_auto_split.rules import space as previous_space
from baseline.stpq.p8_system.build import state,peak
import gc,copy
torch=w.torch
a=w.a
digest=w.selector.digest

def ctx(x,i,file):
    with np.load(file) as z:
        c=a.init(a.Context(x,a.gpu(z['centers']),a.gpu(z['labels']).long(),a.gpu(z['p'])),i)
        c.ev=z['ev']
    return c

def identity(c):
    return dict(centers=digest(c.c),labels=digest(c.lenc),pca=digest(c.p),
                originals=digest(c.originals),mapping=digest(c.mapping),offsets=digest(c.offsets))

def verify_snapshot(d,j,x,i,p,hw):
    key=f'{d}/EQ_{j}'
    if ready(key):return
    oldrow=hist(d,j)
    file=old.CACHE/d/oldrow['state']
    assert sha(file)==oldrow['state_hash']
    c=ctx(x,i,file)
    ident=identity(c)
    assert all(ident[k]==oldrow[k] for k in ident)
    prior,rv=w.select(c,hw,p,True,True)
    before=prior['tiers'][0]
    oldgrid=previous_space(c.ev,i,100,hw)
    new=a.init(copy.copy(c),clean(i))
    newgrid=smq.space(new.ev,new.meta,8,hw)
    after=smq.select(new,hw=hw,fold=p,detail=True)
    s=after['decision']['s']
    same=dict(state=True,ordered_grid=list(oldgrid.items())==list(newgrid.items()),
              ids=prior['times']['ids']==after['times']['ids'],gt=prior['times']['gt']==after['times']['gt'],
              trace=hashobj(before['history'])==hashobj(after['history']),
              decision=hashobj(prior['decision'])==hashobj(after['decision']),
              split=list(s or [])==list(rv['s'] or [])==oldrow['s'],tier=prior['tier']==oldrow['log']['tier']==1)
    oldidx=a.encode(c,rv['s'])
    oldhash=w.fingerprint(oldidx)
    del oldidx
    idx=a.encode(new,s) if s else None
    inv=w.validate(new,idx,s)
    fields=w.fingerprint(idx) if idx else {}
    same.update(index=fields==oldhash==oldrow['hashes'],bytes=sum(inv.values())==oldrow['bytes'])
    proof=after.pop('proof')
    # The original V2-R wrapper drops the replay proof. Its saved history includes
    # every replayed point, cost, F, candidate count and prediction digest.
    after['replay_proof_sha']=hashobj(proof)
    seal(key,dict(j=j,seed=99+j,state=oldrow['state_hash'],identity=ident,same=same,
                  previous=prior['decision'],old_ids=prior['times']['ids'],old_gt=prior['times']['gt'],
                  old_history_sha=hashobj(before['history']),new=after,old_fields=oldhash,fields=fields,
                  inventory=inv,old_history=None if same['trace'] else before['history']))
    print(d,j,'equivalence',same,flush=True)
    w.check()

def run_p(x,i,p,hw,seed):
    c,part=w.partition(x,i,'Y',seed)
    t=sync_time();a.fit(c);part['pca_s']=sync_time()-t
    log=smq.select(c,hw=hw,fold=p)
    s=log['decision']['s']
    t=sync_time();idx=a.encode(c,s) if s else None
    part['encoding_s']=sync_time()-t
    return idx,c,dict(s=s,part=part,log=log)

def trial(d,j,tag,x,i,p,hw,order):
    key=f'{d}/{tag}_{j}'
    if ready(key):return
    seed=max(100,99+j)
    if tag=='G':p=dict(p,eta=.95)
    if tag=='B2':
        file=old.CACHE/d/'P_1.npz'
        assert sha(file)==locked('LOCK')['inputs'][d]['states'][0]
        base=ctx(x,i,file)
    gc.collect();torch.cuda.empty_cache()
    uid=w.check()
    with w.Peak() as meter:
        t=sync_time()
        if tag=='N':
            idx,c,_=w.eng.build(x,i,hw,p,'N');rec={}
        elif tag=='B2':
            c=a.init(a.Context(x,base.c,base.labels),i);t1=sync_time()
            a.fit(c);t2=sync_time()
            log=smq.select(c,hw=hw,fold=p)
            s=log['decision']['s'];t3=sync_time()
            idx=a.encode(c,s) if s else None
        else:
            idx,c,rec=run_p(x,i,p,hw,seed)
        end=sync_time()
    if tag=='B2':
        rec=dict(s=s,log=log,part=dict(layout_s=t1-t,pca_s=t2-t1,selector_s=t3-t2,encoding_s=end-t3))
    rec.update(dataset=d,tag=tag,j=j,seed=137 if tag=='N' else 100 if tag=='B2' else seed,
               order=order,seconds=end-t,uid=uid,peak=peak(meter),ready=idx is not None)
    if tag=='N':
        rec.update(labels=digest(idx.labels().long()),inventory={v['name']:v['bytes'] for v in idx.inventory() if v['kind']=='index'})
        rec['inventory']['mapping']=8*len(x)
        idx.close()
    else:
        rec.update(identity(c),inventory=w.validate(c,idx,rec['s']),hashes=w.fingerprint(idx) if idx else {})
        if j and tag in ('P','G'):
            rec.update(state(c,CACHE/(key+'.npz')))
    rec['bytes']=sum(rec['inventory'].values()) if rec['ready'] else None
    assert w.check()==uid
    seal(key,rec)
    print(d,j,tag,rec['seconds'],rec.get('s'),flush=True)

def boundary(d,x,i,p,hw):
    f=old.CACHE/d/'P_1.npz'
    assert sha(f)==locked('LOCK')['inputs'][d]['states'][0]
    c=ctx(x,i,f)
    for b in (8,9.75):
        key=f'{d}/H_{b}'
        if ready(key):continue
        log=smq.select(c,b,hw=hw,fold=p,detail=True)
        s=log['decision']['s']
        idx=a.encode(c,s) if s else None
        inv=w.validate(c,idx,s)
        log['proof_sha']=hashobj(log.pop('proof'))
        seal(key,dict(s=s,log=log,hashes=w.fingerprint(idx) if idx else {},inventory=inv,bytes=sum(inv.values()) if idx else None,
                     max_h=max(s[0] for s in smq.legal(c.d,b)),state_hash=sha(f)))
        print(d,b,s,log['reason'],flush=True)
        del idx
        w.check()

def main(d):
    assert d in DATASETS
    start=time.time()
    lock=locked('LOCK')
    assert sourcefiles()==lock['code']
    uid=w.check();a.prepare();w.trainer.extension()
    raw,p,hw=cfg(d);i=clean(raw)
    assert i['C']==raw['C']
    # Only allow the base and original split indices as inputs plus base snapshots.
    opened=set()
    allowed={Path(raw[k]).resolve() for k in ('base','base_ids') if k in raw}
    def guard(event,args):
        if event!='open' or not isinstance(args[0],(str,bytes)) or not str(args[1]).startswith('r'):return
        f=Path(os.fsdecode(args[0])).resolve()
        if f.suffix in ('.npy','.npz','.pt','.fvecs','.bin'):
            if f not in allowed and not (f.parent==old.CACHE/d and f.name in [f'P_{j}.npz' for j in range(1,6)]):raise PermissionError(f)
            opened.add(str(f))
        if f.is_relative_to(V) and not (f.is_relative_to(OUT) or (f.parent==old.OUT/d and f.name.startswith('BUILD_'))):
            raise PermissionError(f)
    sys.addaudithook(guard)
    x,_=stream.stream(d,raw,False)
    if d in CORE:
        for j in range(1,6):verify_snapshot(d,j,x,raw,p,hw)
        for j in range(6):
            for order,tag in enumerate('PN' if j%2==0 else 'NP'):trial(d,j,tag,x,i,p,hw,order)
        for j in range(6):trial(d,j,'B2',x,i,p,hw,0)
        if d=='DBPEDIA':
            for j in range(6):trial(d,j,'G',x,i,p,hw,0)
    else:boundary(d,x,i,p,hw)
    if not ready(d+'/BASE_DONE'):
        seal(d+'/BASE_DONE',dict(uid=uid,start=start,end=time.time(),opened=sorted(opened),code=sha(Path(__file__))))
if __name__=='__main__':main(sys.argv[1])
