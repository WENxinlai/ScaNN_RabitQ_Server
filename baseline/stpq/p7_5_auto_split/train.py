"""LODO using only independent base traces. No measured query labels or test cost."""
from .rules import *
def restricted(grid,i,hw,lookup,eta,limit,k):
    return score(i,hw,[r for s in pool(grid,eta,limit,k,'B') for r in lookup[s]])
def result(grid,i,hw,tr):
    lookup=defaultdict(list)
    for r in estimates(grid,grid,tr,i,hw):lookup[r['s']].append(r)
    return lookup
def fit():
    hw=lock75('PARAMETERS');rows=[];diagnostics=[];start=time.time()
    for d in DATASETS:
        a=read(OUT/d/'TRACE.json')
        i=lock75(d+'/INPUT');ev=np.load(i['pca'])['eigenvalues'].astype(float)
        z=next(y for y in a['samples'] if y['scheme']=='random' and y['n']==128 and y['seed']==100)
        u=a['validation'];assert not set(u['ids'])&set(z['ids'])
        for pct in (100,120):
            grid=space(ev,i,pct,hw);lookup=result(grid,i,hw,z)
            valid=score(i,hw,estimates(grid,grid,u,i,hw))
            def label(choice):
                s=choice['s'];ret=min(1.,min(x[0] for x in valid.values())/valid[s][0]) if s in valid else 0.
                return dict(ret=ret,pass90=ret>=.9,covered=s in valid,equal=bool(s and grid[s]['bytes']<=i['meta']['cap_bytes']))
            for eta,limit in itertools.product(ETAS,LIMITS):
                a1=analytic(grid,i,hw,pool(grid,eta,limit,8,'A'))
                b1={}
                for k in (3,5,8):
                    b1=restricted(grid,i,hw,lookup,eta,limit,k)
                    if b1:break
                for route,sc in [('A',a1),('B',b1)]:
                    for eps in EPS:
                        dec=choose(grid,i,sc,eps)
                        rows.append(dict(dataset=d,budget=pct,route=route,eta=eta,limit=limit,epsilon=eps,s=dec['s'],**label(dec)))
            print(d,pct,len(valid),len(grid),flush=True)
    csv_write(OUT/'BASE_PROXY.csv',rows)
    configs={}
    for leave in sorted({group(d) for d in DATASETS})+['deployment']:
        by=defaultdict(list)
        for r in rows:
            if group(r['dataset'])!=leave:by[r['route'],r['eta'],r['limit'],r['epsilon']].append(r)
        def metric(k):
            lst=by[k]
            def count(pct):
                sub=[r for r in lst if r['budget']==pct]
                return sum(all(v['pass90'] for v in sub if group(v['dataset'])==fold) for fold in set(group(r['dataset']) for r in sub))
            return (-count(120),-count(100),-min(r['ret'] for r in lst),int(k[0]=='B'),k[3],k[1],k[2])
        win={}
        for route in ['A','B']:
            k=min((x for x in by if x[0]==route),key=metric)
            win[route]=dict(eta=k[1],limit=k[2],epsilon=k[3],key=metric(k))
        win['main']=min(['A','B'],key=lambda r:win[r]['key'])
        win['train']=[d for d in DATASETS if group(d)!=leave]
        configs[leave]=win
        print(leave,win['main'],win['A'],win['B'])
    seal('FOLDS',dict(folds=configs,wall_s=time.time()-start,trace_hashes={d:sha(OUT/d/'TRACE.json') for d in DATASETS}))
if __name__=='__main__':fit()
