"""Evaluator only. Reuse P8 online calls and timing, redirect only checkpoint I/O."""
from .worker import *
from baseline.stpq.p8_system import evaluate as ev
from baseline.stpq.p7_6_budget.formal import reference,best
from baseline.stpq.p7_auto_split import formal as f

run_points=types.FunctionType(ev.run_points.__code__,dict(vars(ev),OUT=OUT,CACHE=CACHE,
        locked=locked,seal=seal),argdefs=ev.run_points.__defaults__)
def restore(d,x,i,row):
    state=CACHE/d/row['state']
    assert sha(state)==row['state_hash']
    with np.load(state) as z:
        c=a.init(a.Context(x,a.gpu(z['centers']),a.gpu(z['labels']).long(),a.gpu(z['p'])),i)
        c.ev=z['ev']
    assert selector.digest(c.originals)==row['originals']
    return c

def window(i,k):
    tc,r=k[-2:] if k else (max(i['C']),max(i['R']))
    return [(u,v) for u,v in old8.points(i) if r==v and abs(TCS.index(tc)-TCS.index(u))<=1]

def measurement(d,tag,c,q,g,s,work,proof=None):
    if not work:return {}
    rows=run_points(d,tag,{'P':c},q,g,[('P',s,tc,r) for tc,r in work],proof)
    return {ev.point_key(x):x for x in rows['rows']}

def exact_topr(c,q,g,idx,tc,r):
    ids,_,e=a.api.search(idx,q,tc,r,c.inp['L'],c.inp['mode'],details=True)
    pos=e['candidates'].long()
    orig=c.originals[pos.clamp_min(0)].masked_fill(pos<0,-1)
    hits=0
    for db,qq,gg in zip(orig.split(128),q.split(128),g[:,:10].split(128)):
        scores=(c.x[db.clamp_min(0)]*qq[:,None]).sum(-1).masked_fill_(db<0,-torch.inf)
        # Use original ID as the secondary key.
        ranked=a.old.topk(scores,db,10)[1]
        hits+=int(f.v.overlap(ranked,gg).sum())
    return dict(fp32=hits/(10*len(q)),candidate_hash=selector.digest(orig),
                recall=float(f.v.overlap(ids,g[:,:10]).sum())/(10*len(q)))

def nmse(c,idx):
    err=energy=0.
    for j in range(0,len(c.originals),8192):
        sl=slice(j,j+8192);ids=c.originals[sl]
        far=idx['far'][sl]
        b=(torch.stack([far&15,far>>4],2).flatten(1).float()-7.5)*idx['scale_far'][sl,None]
        m=(idx['mid'][sl].float()-127.5)*idx['scale_mid'][sl,None]
        truth=(c.x[ids]-c.c[c.labels[ids]])@idx['p']
        err+=float((truth-torch.cat([idx['head'][sl].float(),m,b],1)).square().sum())
        energy+=float(truth.square().sum())
    return err/energy

def diagnostics(d,x,i,q,g):
    key=d+'/DIAG'
    if path(key).exists():return locked(key)
    p8=old8.locked('SELECTOR_LOCK')['decisions'][d]
    s=tuple(p8['S'])
    control=old8.locked(d+'/MAIN_PLAN')['rows'][-1]['points']['S']
    base,row=ev.restore(d,x,i,1)
    dev=locked(d+'/DEV')
    diag={}
    for mode in 'XY':
        r=dev[mode]
        same=all(r[k]==row[k] for k in ('labels','centers','originals','pca'))
        if same:
            routes=old8.locked(d+'/ROUTE_F')['rows']
            src='F_GRID' if p8['S']==p8['F'] else 'S_GRID'
            grid=[v for v in old8.locked(d+'/'+src)['rows'] if (v['C'],v['R']) in window(i,control)]
        else:
            ctx=restore(d,x,i,r)
            routes=ev.metrics(ctx,q,g)[0]['rows']
            grid=list(measurement(d,'CONTROL_'+mode,ctx,q,g,s,window(i,control)).values())
            del ctx
        diag[mode]=dict(p8_match=same,route=routes,control=grid)
    if d.startswith('LAION'):
        checks=[]
        for label in 'FS':
            shape=tuple(p8[label]);idx,inv=f.make(base,shape)
            assert sum(inv.values())==646970884 and sum(x*y for x,y in zip(shape,[16,8,4]))==4992
            if label=='F':assert fingerprint(idx)==row['hashes']
            e=nmse(base,idx)
            for tc in (96,512,2000):
                obs=next(x for x in old8.locked(d+'/'+label+'_GRID')['rows'] if x['C']==tc and x['R']==256)
                a0=exact_topr(base,q,g,idx,tc,256)
                checks.append(dict(label=label,shape=shape,nmse=e,match=a0['recall']==obs['recall'],**a0,
                      **{k:obs[k] for k in ['C','R','scans','U','A','S','qps','rmse','bytes']}))
            del idx
        diag['rerank']=checks
    return seal(key,diag)

def assess(pool,shapes,i):
    goals=i['targets']
    ref=reference(pool,goals,i['meta']['cap_bytes']*6//5)[0]
    out=[]
    for goal in goals:
        selected={k:best(pool,s,goal) if s else None for k,s in shapes.items()}
        selected['ref']=best(pool,ref,goal) if ref else None
        ratio=pool[selected['P']]['qps']/pool[selected['ref']]['qps'] if selected['P'] and ref else None
        out.append(dict(target=goal,selected=selected,ratio=ratio))
    return out

def experiment(d,x,i,q,g,dec):
    expanded=False
    first=None
    for j,row in enumerate(dec,1):
        tag=d+f'/T{j}'
        k=tag+'_PLAN'
        c=restore(d,x,i,next(b for b in locked(d+f'/BUILD_{j}')['rows'] if b['path']=='P'))
        shapes={v:tuple(row[v] or ()) for v in ['P','B','reference']}
        uniq=sorted(set(shapes.values())-{()})
        proof={('P',shapes['P']):row['hashes']} if shapes['P'] else {}
        ctx={'P':c}
        if not path(k).exists():
            pool={};sources=[];grid=old8.points(i)
            def add(s,pts,more=False):
                pts=sorted(set((tc,r) for tc,r in pts if (s,tc,r) not in pool))
                if not pts:return
                # Deduplicate already observed diagnostic controls on identical state.
                if j==1:
                    m=locked('DECISION_LOCK')['mode']
                    dev=locked(d+'/DEV')[m]
                    if row['state']==dev['state_hash']:
                        for v in locked(d+'/DIAG')[m]['control']:
                            if tuple(v['s'])==s and (v['C'],v['R']) in pts:
                                pool[ev.point_key(v)]=dict(v,origin='control_'+m)
                                pts.remove((v['C'],v['R']))
                if not pts:return
                part=f'T{j}_'+f.name(s)+('_more' if more else '')
                source=measurement(d,part,c,q,g,s,pts,proof)
                sources.append(part)
                for key,v in source.items():pool[key]=dict(v,origin=part)
            for s in uniq:
                add(s,grid if j==1 else [p for a0 in first for key,u in shapes.items() if u==s
                                  for p in window(i,a0['selected'][key])])
            initial=assess(pool,shapes,i)
            extend=bool(j>1 and not d.startswith('LAION') and not expanded and any(
                z['ratio'] is None or .88<=z['ratio']<=.92 for z in initial))
            if extend:
                for s in uniq:add(s,grid,True)
            final=assess(pool,shapes,i)
            if j==1:
                assert len(pool)==len(grid)*len(uniq)
                native={ev.point_key(v):v for v in old8.locked(d+'/N_GRID')['rows']}
                assert len(native)==13
                for res in final:res['selected']['N']=best(native,(),res['target'])
            items=sorted({('N' if name=='N' else 'P',*pt) for res in final for name,pt in res['selected'].items()
                          if name in ('P','ref','N') and pt})
            seal(k,dict(time=time.time(),seed=row['seed'],shapes=shapes,expanded=extend,initial=initial,
                final=final,points=items,files=sources,count=len(pool),grid=[{u:v for u,v in z.items() if u!='raw'} for z in pool.values()]))
        plan=locked(k)
        expanded|=plan['expanded']
        if j==1:
            first=plan['final']
            ctx['N']=ev.native_context(d,x,i)
        items=[(key,tuple(s),tc,r) for key,s,tc,r in plan['points']]
        run_points(d,f'T{j}_PAIRED',ctx,q,g,items,proof,True)
        del ctx,c
def main(d):
    lock=locked('INDEX_LOCK');assert lock['time']<time.time()
    i,_,_=start(d)
    x,_=eng.base(d,i,False)
    k=d+'/TEST'
    if not path(k).exists():seal(k,dict(time=time.time(),index=sha(path('INDEX_LOCK')),pid=os.getpid()))
    q,g=f.test(d)
    ref=old8.locked(d+'/TEST')
    assert selector.digest(q)==ref['query'] and ref['gt'] in (selector.digest(g),selector.digest(g.int()))
    diagnostics(d,x,i,q,g)
    experiment(d,x,i,q,g,lock['decisions'][d])
if __name__=='__main__':main(sys.argv[1])
