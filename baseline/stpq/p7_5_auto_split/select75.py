from .gpu import *
from .rules import *
def run(c,pct,hw,params,route,detail=False):
    start=sync_time();i=c.inp
    if route=='p7':
        z,_,_,_=old7.select(c,pct,hw)
        return dict(seconds=sync_time()-start,decision=z['joint'],times=z['times'],visits=z['visits'])
    grid=space(c.ev,i,pct,hw)
    if route=='A':
        d=fixed(grid,i,hw,params)
        return dict(seconds=sync_time()-start,decision=d)
    ids=sample(c,128,100,'random');q=c.x[ids]
    t=sync_time();vals,g=old7.dense(c,q,ids);gt=g[:,:10]
    gaps=(vals[:,9]-vals[:,10]).cpu().tolist()
    times=dict(sample_grid=t-start,exact=sync_time()-t)
    visits=[];selected=[];history=[];prev=set();d=dict(s=None,reason='no_legal_shape')
    for k,limit in ([(3,256),(5,256)] if route=='B' else [])+[(8,j) for j in [256,512,1024,2000]]:
        a=sync_time();keep=pool(grid,params['eta'],params['limit'],k,'B')
        if not keep or (tuple(keep),limit) in prev:continue
        prev.add((tuple(keep),limit))
        h=max(x[0] for x in keep)
        layers,data,tm=old7.prefix(c,ids,q,gt,limit,h)
        t=sync_time()
        tr=dict(gaps=gaps,layers=[dict(h=j,C=C,R=R,**v) for (j,C,R),v in layers.items()])
        pred=estimates(grid,keep,tr,i,hw)
        sc=score(i,hw,pred)
        d=choose(grid,i,sc,params['epsilon'])
        close=False
        if d['s']:
            pts={(x['C'],x['R']):x for x in pred if x['s']==d['s']}
            close=min(pts[C,R]['pred']-g for g,(_,C,R) in zip(i['targets'],d['proxy']))<=.005
        tm['model']=sync_time()-t;t=sync_time()
        if not selected and (close or not sc) and any(all(any(x['s']==s and x['S']>=g for x in pred) for g in i['targets']) for s in keep):
            selected,reasons=old7.rank(c,pred,i['targets'])
            assert len(selected)<=3*len(i['targets'])
        rep=[]
        if selected:
            rep=old7.replay(c,q,gt,data,pred,selected)
            d=choose(grid,i,score(i,hw,rep,'F'),params['epsilon'])
        tm.update(replay=sync_time()-t,window=k,maxC=limit,h=h,n_shapes=len(keep),n_replayed=len(selected),encoded=sum(max((x['n_encoded'] for x in rep if x['s']==s),default=0) for s in selected),merges=sum(C<=limit for C in i['C']),duration=sync_time()-a)
        if detail:history.append(dict(keep=keep,selection=selected,decision=d,replay=rep))
        visits.append(tm);del data
        if d['s']:break
    return dict(seconds=sync_time()-start,decision=d,times=times,visits=visits,history=history)
def measure(ds):
    prepare();hw=lock75('PARAMETERS');p=lock75('FOLDS')['folds'][group(ds)]
    c=load(ds);dest=OUT/ds
    f=dest/'CALIBRATION.json'
    trials=read(f) if f.exists() else []
    for pct in (120,100):
        for j in range(6):
            for route in ['A','B','full','p7'][::1 if j%2 else -1]:
                if any(x['trial']==j and x['budget']==pct and x['method']==route for x in trials):continue
                check();torch.cuda.reset_peak_memory_stats()
                z=run(c,pct,hw,p.get(route,p['B']),route,detail=not j)
                z.update(trial=j,budget=pct,method=route,torch_peak=torch.cuda.max_memory_allocated(),uuid=check())
                trials.append(z);dump(f,trials)
                print(ds,pct,j,route,z['decision']['s'],z['seconds'],flush=True)
    seal(ds+'/DECISIONS',dict(time=time.time(),main=p['main'],choices={pct:{r:next(x['decision'] for x in trials if x['trial']==1 and x['method']==r and x['budget']==pct) for r in ('A','B','p7','full')} for pct in [100,120]}))
if __name__=='__main__':measure(sys.argv[1])
