"""Single-use V2-R. No formal data, branch by tier only."""
import copy
from .core import *
from baseline.stpq.p8_system.engine import a,selector,torch
from baseline.stpq.p7_5_auto_split.rules import cost,estimates,space

def neighbor(c,s,grid):
    h,m,t=s
    u=(h+32,m-96,t+64)
    if not supported(u) or u not in grid:return None
    if resident(c.meta,s)!=resident(c.meta,u):return None
    return u

def predict(z,grid,shapes):
    i=z.c.inp
    trace=dict(gaps=z.gaps,layers=[dict(h=h,C=tc,R=r,**x) for (h,tc,r),x in z.layers.items() if h in z.widths])
    return estimates(grid,shapes,trace,i,z.hw)

def plans(i,rows,shapes):
    result=[]
    for s in shapes:
        by=[x for x in rows if x['s']==s]
        for goal in i['targets']:
            passing=[x for x in by if x['pred']>=goal]
            if passing:
                x=min(passing,key=lambda x:(x['cost'],x['C'],x['R']))
            else:
                x=min(by,key=lambda x:(-x['pred'],x['cost'],x['C'],x['R']))
            k=i['C'].index(x['C'])
            result.append(dict(s=s,target=goal,estimated=x['pred'],cost=x['cost'],
                     fallback=not passing,points=[(tc,x['R']) for tc in i['C'][k:k+2]]))
    return result

def replay(c,z,s,points,data,layers):
    # All keys below refer to original nonzero row IDs, never inverted positions.
    union=torch.cat([data[s[0],tc][0][:,:r].flatten() for tc,r in points]).unique()
    union=union[union>=0]
    assert len(union)<len(c.mapping)
    idx=a.encode(c,s,union)
    qr=z.q@idx['p']
    out=[]
    for tc,r in points:
        ci,sv=data[s[0],tc]
        sub=ci[:,:r].contiguous()
        assert not (sub==z.ids[:,None]).any()
        pos=torch.searchsorted(union,sub).int().masked_fill_(sub<0,-1)
        ids=a.api.extension('fp16').fused(sv[:,:r].contiguous(),pos,idx['mid'],idx['far'],
            idx['scale_mid'],idx['scale_far'],qr,idx['head'],idx['beta_head'],idx['beta_aux'],
            idx['originals'],c.inp['L'],r,c.inp['mode'],False)[0]
        hits=(ids[:,:,None]==z.gt[:,None,:]).any(1).sum(1)
        w=layers[s[0],tc,r]
        val=float(hits.sum())/z.gt.numel()
        assert val<=w['S']<=w['A']<=w['U']
        out.append(dict(s=s,C=tc,R=r,**w,F=val,hits=hits.tolist(),
                        cost=cost(c.inp,z.hw,s,tc,r,w['scans'],w['reuse'])))
    return dict(s=s,encoded=len(union),fraction=len(union)/len(c.mapping),rows=out)

def compare(shapes,plan,results):
    good=[];prices=[];choices=[]
    for s,record in zip(shapes,results):
        selected=[];price=[]
        for goal in [p for p in plan if p['s']==s]:
            g=goal['target']
            options=[v for v in record['rows'] if (v['C'],v['R']) in goal['points']
                     and v['F']>=g and v['S']>=g]
            w=min(options,key=lambda v:(v['cost'],v['C'],v['R']),default=None)
            selected.append([w['C'],w['R']] if w else None)
            price.append(w['cost'] if w else None)
        good.append(sum(v is not None for v in selected))
        prices.append(price);choices.append(selected)
    n=len(prices[0])
    upgrade=good[1]==n and (good[0]!=n or (prices[1][-1]<prices[0][-1] and
                   all(y<=x for x,y in zip(*prices))))
    return dict(change=upgrade,status='CHANGE' if upgrade else 'KEEP' if max(good)==n else 'LOW_CONFIDENCE',
                counts=good,prices=prices,choices=choices,s=shapes[int(upgrade)])

def select(c,hw,fold,review,detail=False):
    cap=c.meta['cap_bytes'];start=sync_time()
    # Retain the original request for incremental extension only if a legal neighbor exists.
    z=selector.Request(c,hw,fold,2,detail)
    tiers=[]
    for b in (cap,cap*6//5):
        tiers.append(z.tier(b))
        if tiers[-1]['decision']['s']:break
    dec=tiers[-1]['decision'];s=dec['s']
    log=dict(tier=len(tiers) if s else 0,decision=dec,tiers=tiers,times=getattr(z,'times',{}),seconds=sync_time()-start)
    skip=dict(change=False,status='SKIP',s=s,seconds=0.)
    if not review or log['tier']!=2:return log,skip
    t=sync_time()
    grid=space(c.ev,c.inp,120,hw)
    other=neighbor(c,s,grid)
    if not other:return log,dict(skip,status='ILLEGAL',seconds=sync_time()-t)
    shapes=[s,other]
    z.widths=sorted([s[0],other[0]])
    limit=tiers[-1]['visits'][-1]['maxC']
    extra={}
    if any((h,limit) not in z.merged for h in z.widths):
        _,_,extra=z.scan(max(z.widths),limit)
    pred=predict(z,grid,shapes)
    plan=plans(c.inp,pred,shapes)
    allowed=sorted(set(tc for p in plan for tc,r in p['points']))
    plan_s=sync_time()-t
    orig_ids=z.ids
    del z
    tick=sync_time()
    ctx=copy.copy(c);ctx.inp=dict(c.inp,C=allowed)
    w=selector.Request(ctx,hw,fold,2,False)
    ids=a.old.samples(c,512,2026)
    w.ids=ids[~torch.isin(ids,orig_ids)][:256]
    assert len(w.ids)==256 and not torch.isin(w.ids,orig_ids).any()
    w.q=c.x[w.ids];sep=sync_time()
    w.gt=a.old7.dense(c,w.q,w.ids,k=10)[1]
    assert not (w.gt==w.ids[:,None]).any()
    gt_s=sync_time()-sep
    w.widths=sorted([s[0],other[0]])
    layers,data,tm=w.scan(max(w.widths),max(allowed))
    sep2=sync_time()
    res=[]
    for u in shapes:
        work=sorted(set(p for b in plan if b['s']==u for p in b['points']))
        res.append(replay(ctx,w,u,work,data,layers))
    verdict=compare(shapes,plan,res)
    verdict.update(plan=plan,first_pred=pred,results=res,sample_ids=w.ids.tolist(),initial_ids=orig_ids.tolist(),
                   first_extra=extra,plan_s=plan_s,sample_s=sep-tick,gt_s=gt_s,prefix=tm,replay_s=sync_time()-sep2)
    verdict['seconds']=sync_time()-t
    return log,verdict
