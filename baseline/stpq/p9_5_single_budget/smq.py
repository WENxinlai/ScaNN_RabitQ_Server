"""Single payload budget. All numerical primitives come from the P8.5 path."""
from fractions import Fraction
from pathlib import Path
import hashlib
import json
import numpy as np
from baseline.stpq.p5_lite.common import resident, sync_time, TCS
from baseline.stpq.p7_5_auto_split.rules import pool, estimates, score

def budget(value):
    b = Fraction(str(value))
    if b <= 0:
        raise ValueError('B_avg must be positive and finite')
    return b

def legal(d, B_avg=8):
    b = budget(B_avg)
    if d % 32:
        return
    for h in range(32, min(256,d-64)+1,32):
        for m in range(32,d-h,32):
            t = d-h-m
            if max(m,t) <= 1472 and (16*h+8*m+4*t)*b.denominator <= d*b.numerator:
                yield h,m,t

def space(ev,meta,B_avg,hw):
    if len(ev)!=meta['d'] or not np.isfinite(ev).all():
        raise ValueError('invalid residual spectrum')
    a=np.maximum(ev,0.0)
    p=np.r_[0.,a.cumsum()]
    q=np.r_[0.,(a*a).cumsum()]
    if not p[-1] or not q[-1]:
        return {}
    out={}
    for s in legal(len(ev),B_avg):
        h,m,t=s
        k,l=hw['coeff']['8/'+str(m)],hw['coeff']['4/'+str(t)]
        def error(v):
            return k*(v[h+m]-v[h])+l*(v[-1]-v[h+m])
        out[s]=dict(s=s,bytes=resident(meta,s),E1=p[h]/p[-1],E2=q[h]/q[-1],
                    E=error(p),D=error(p)/p[-1],Dsq=error(q)/q[-1],bits=4+(12*h+4*m)/len(ev))
    return out

def choose(grid,scores,eps):
    if not scores:
        return dict(s=None,reason='no_common_shape',eligible=0)
    vals=sorted(v[0] for v in scores.values())
    best=vals[0]
    s=min((s for s in scores if scores[s][0]<=best*(1+eps)),
          key=lambda s:(grid[s]['bytes'],scores[s][0],s))
    return dict(s=s,bytes=grid[s]['bytes'],bits=grid[s]['bits'],J=scores[s][0],
                Jstar=best,margin=vals[1]-best if len(vals)>1 else None,
                eligible=len(scores),proxy=scores[s][1])

def workload(meta, targets, batch, R, L=32, mode=0):
    goals=sorted(set(targets))
    if not goals or not all(0<g<=1 for g in goals) or batch<=0:
        raise ValueError('invalid targets or batch')
    if L not in (16,32) or not R or set(R)-{16,32,64,128,256}:
        raise ValueError('unsupported workload')
    return dict(meta={k:meta[k] for k in ('n','d','nonzero_n','nclusters')},
                targets=goals,batch=batch,R=sorted(set(R)),L=L,mode=mode,C=TCS)

def model():
    return json.loads(Path(__file__).with_name('model.json').read_text())

def select(c, B_avg=8, *, hw=None, fold=None, detail=False):
    """Input context contains only base rows, partition, PCA and workload."""
    from baseline.stpq.p7_6_budget import selector as kernel
    start=sync_time()
    i=c.inp
    hw=model() if hw is None else hw
    params=fold or dict(eta=.95,limit=.00025,epsilon=0)
    b=budget(B_avg)
    grid=space(c.ev,c.meta,b,hw)
    z=kernel.Request(c,hw,params,2,detail)
    visits=[]; selected=[]; history=[]; prev=set()
    d=dict(s=None,reason='no_legal_shape' if not any(legal(c.d,b)) else 'zero_spectrum')
    if grid:
        z.init()
    for k,limit in [(3,256),(5,256)]+[(8,j) for j in [256,512,1024,2000]]:
        if not grid:
            break
        a=sync_time()
        keep=pool(grid,params['eta'],params['limit'],k,'B')
        key=tuple(keep),limit
        if not keep or key in prev:
            continue
        prev.add(key)
        z.widths=sorted({s[0] for s in keep})
        h=z.widths[-1]
        layers,data,tm=z.scan(h,limit)
        t=sync_time()
        tr=dict(gaps=z.gaps,layers=[dict(h=j,C=C,R=R,**v) for (j,C,R),v in layers.items()])
        pred=estimates(grid,keep,tr,i,hw)
        sc=score(i,hw,pred)
        d=choose(grid,sc,params['epsilon'])
        tentative=d
        close=False
        if d['s']:
            pts={(x['C'],x['R']):x for x in pred if x['s']==d['s']}
            close=min(pts[C,R]['pred']-g for g,(_,C,R) in zip(i['targets'],d['proxy']))<=.005
        tm['model']=sync_time()-t
        t=sync_time()
        if not selected and (close or not sc) and any(all(any(x['s']==s and x['S']>=g for x in pred)
                for g in i['targets']) for s in keep):
            selected,_=kernel.old7.rank(c,pred,i['targets'])
            assert len(selected)<=3*len(i['targets'])
        rep=[];new=hits=0
        if selected:
            rep,new,hits=kernel.replay(c,z.q,z.gt,data,pred,selected,True,z.proof,z.cache)
            d=choose(grid,score(i,hw,rep,'F'),params['epsilon'])
        tm.update(replay=sync_time()-t,window=k,maxC=limit,h=h,n_shapes=len(keep),
                  n_replayed=len(selected),encoded=new,reused=hits,duration=sync_time()-a)
        if detail:
            history.append(dict(keep=keep,selection=selected,decision=d,replay=rep,no_replay=tentative,
                coverage=[max(x['S'] for x in pred if x['s']==s) for s in keep],
                pred_hash=hashlib.sha256(repr(pred).encode()).hexdigest()))
        visits.append(tm)
        if d['s']:
            break
    if d['s']:
        assert d['s'] in grid
    failure=None if d['s'] else ('replay_no_common_shape' if selected else d['reason'])
    return dict(budget=str(b),decision=d,reason=failure,visits=visits,times=getattr(z,'times',{}),
                proof=z.proof,history=history,seconds=sync_time()-start)

def build(x, targets, batch, R, *, L=32, mode=0, B_avg=8, seed=100, fold=None, hw=None):
    """Build from normalized GPU FP32 rows. Returns (index or None, decision log)."""
    from baseline.stpq.p8_5_transfer import worker as w
    from baseline.stpq.p5_lite.common import configure
    configure()
    n,d=x.shape
    if not x.is_cuda or x.dtype!=w.torch.float32 or not x.is_contiguous():
        raise ValueError('expected contiguous GPU FP32 base')
    budget(B_avg)
    info=workload(dict(n=n,d=d,nclusters=2000,nonzero_n=n),targets,batch,R,L,mode)
    if not any(legal(d,B_avg)):
        return None,dict(reason='no_legal_shape',decision=dict(s=None))
    ctx,_=w.partition(x,info,'Y',seed)
    ctx.meta['nonzero_n']=len(ctx.mapping)
    w.a.fit(ctx)
    log=select(ctx,B_avg,hw=hw,fold=fold)
    s=log['decision']['s']
    return (w.a.encode(ctx,s) if s else None),log

def search(index, q, C, R, *, L=32, mode=0):
    from baseline.stpq.p4_mode_a import api
    return api.search(index,q,C,R,L,mode)[0]
