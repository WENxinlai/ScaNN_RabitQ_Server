"""Recompute all ratios from the same session's paired observations."""
from .common import *
import csv
from statistics import median

def dist(v):
    a,b,c=map(float,np.percentile(v,[25,50,75]))
    return dict(q25=a,median=b,q75=c,iqr=c-a)

def interval(x):
    return np.percentile(x,[2.5,97.5]).tolist()

def time_ci(v):
    x=np.array(v)
    k=np.random.default_rng(100).integers(0,len(x),(2000,len(x)))
    return interval(np.median(x[k],axis=1))

def write(name,rows):
    if rows:csv_write(OUT/(name+'.csv'),rows)

def construction():
    trials=[];summ=[];components=[];states=[];memory=[]
    for d in DATASETS:
        records=[];i=locked(d+'/INPUT')['input']
        for j in range(1,6):
            z=locked(d+f'/BUILD_{j}')
            by={x['path']:x for x in z['rows']}
            r=dict(dataset=d,trial=j,order=''.join(by),uuid=z['uuid'])
            for name,row in by.items():
                r[name]=row['seconds']
                memory.append(dict(dataset=d,trial=j,path=name,resident=row['bytes'],
                        **row['inventory'],**row['peak']))
                if name=='N':continue
                sel=row['selection']
                r[name+'_calibration']=sel['seconds'];r[name+'_s']=row['s']
                r[name+'_tier']=sel['tier'];r[name+'_resident']=row['bytes']
                r[name+'_tier2_s']=sel['tiers'][1]['seconds'] if len(sel['tiers'])>1 else None
                states.append(dict(dataset=d,trial=j,path=name,hash=row['state_hash'],cache=str(CACHE/d/row['state']),
                    mapping=row['mapping'],offsets=row['offsets'],centers=row['centers'],labels=row['labels'],
                    pca=row['pca'],shape=row['s'],tier=sel['tier'],shadow=row.get('shadow'),budget=row['budget_ok']))
            for k in 'NQ':
                if by['F']['ready'] and by[k]['ready']:
                    r['F_'+k]=r['F']/r[k];r['saved_vs_'+k]=r[k]-r['F']
            r['N_Q_same_labels']=by['N']['labels']==by['Q']['labels']
            records.append(r);trials.append(r)
        summary=dict(dataset=d)
        for k in ['N','Q','F','F_N','F_Q','saved_vs_N','saved_vs_Q','F_calibration','Q_calibration']:
            v=[r[k] for r in records if k in r]
            if not v:continue
            lo,hi=time_ci(v)
            summary.update({k+'_'+a:b for a,b in dict(**dist(v),lo=lo,hi=hi).items()})
        summary['pass110']=summary.get('F_N_median',2)<=1.1
        summary['stable']=summary.get('F_N_hi',2)<1
        summ.append(summary)
        for k in ('Q','F','matched'):
            rec=locked(d+'/PROFILE')[k]
            components.append(dict(dataset=d,path=k,**{m:v for m,v in rec.items() if m!='events'},
                                   **{'event_'+k0:v for k0,v in (rec.get('events') or {}).items()}))
    for n,r in [('BUILD_TRIALS',trials),('BUILD_SUMMARY',summ),('PARTITION_COST',components),('STATES',states),('MEMORY',memory)]:write(n,r)
    return summ

def matched(x,y):
    if not x or not y:return {}
    a,h=x;b,g=y
    A,B=[np.array(p['raw']).mean(1).reshape(5,2) for p in (a,b)]
    rng=np.random.default_rng(100)
    k=rng.integers(0,5,(2000,5))
    f=lambda z:np.median(z[k].reshape(2000,10),axis=1)
    lo,hi=interval(f(B)/f(A))
    assert len(h)==len(g)
    delta=(h.astype(float)-g)*10
    rec_ci=interval(np.concatenate([delta[rng.integers(0,len(h),(100,len(h)))].mean(1) for _ in range(20)]))
    return dict(ratio=a['qps']/b['qps'],lo=lo,hi=hi,recall_delta_pp=delta.mean(),recall_lo=rec_ci[0],recall_hi=rec_ci[1],rounds=5)

def observations(d,tag):
    src=d+'/'+tag+'_PAIRED'
    a=locked(src);counts=np.load(CACHE/(src+'.npz'))['hits'] if a['rows'] else []
    if len(counts):assert ah(counts)==a['hits_hash']
    data={}
    for r,h in zip(a['rows'],counts,strict=True):
        assert int(h.sum())==r['hit_total'] and np.shape(r['raw'])==(10,3)
        assert np.isclose(r['qps'],len(h)/np.median(np.mean(r['raw'],1)),rtol=1e-10)
        data[r['partition'],tuple(r['s']),r['C'],r['R']]=(r,h)
    for z in locked(d+'/'+tag+'_PLAN')['rows']:
        current={}
        for k,p in z['points'].items():
            current[k]=data[p[0],tuple(p[1]),p[2],p[3]] if p else None
        yield z,current

def passes(point,goal):
    return bool(point and target_ok(point[0]['hit_total'],point[0]['batch'],goal))

def append_pair(out,x,y,goal,prefix):
    if passes(x,goal) and passes(y,goal):
        for k,v in matched(x,y).items():out[prefix+'_'+k]=v

def simple(x):
    return {k:v for k,v in x.items() if k not in ('raw','id_hash','repeat_changed','repeat_hits')}

def summarize():
    sel=locked('SELECTOR_LOCK')['decisions']
    main=[];allpoints=[];stability=[];rebuild=[];route=[];curves=[];ret=[];alerts=[];sweeps=[];same=[]
    for d in DATASETS:
        i=locked(d+'/INPUT')['input'];cap=i['meta']['cap_bytes'];dec=sel[d]
        for part in ('F','Q'):
            a=locked(d+'/ROUTE_'+part)
            for r in a['rows']:route.append(dict(dataset=d,path=part,**r,empty=a['empty'],cv=a['cv'],sizes=a['sizes'],residual=a['residual']))
        grids={}
        for k in 'NQSF':
            src='Q_HISTORY' if k=='Q' else ('F_GRID' if k=='S' and dec['S']==dec['F'] else k+'_GRID')
            a=locked(d+'/'+src)
            grid={(r['C'],r['R']):r for r in a['rows']}
            if k=='Q':
                for p in grid.values():
                    p.update(route_loss=1-p['U'],local_loss=p['U']-p['A'],merge_loss=p['A']-p['S'],rerank_loss=p['S']-p['recall'])
            grids[k]=grid
            for x in grid.values():
                dom=any(t['recall']>=x['recall'] and t['qps']>=x['qps'] and
                      (t['recall']>x['recall'] or t['qps']>x['qps']) for t in grid.values())
                curves.append(dict(dataset=d,path=k,lineage=src,pareto=not dom,**simple(x)))
        for c,r in points(i):
            row=dict(dataset=d,C=c,R=r)
            for k in 'QSF':
                for field in ['qps','recall','scans','U','A','S','local_loss','merge_loss','rerank_loss']:
                    row[k+'_'+field]=grids[k].get((c,r),{}).get(field)
            same.append(row)
        for z,obs in observations(d,'MAIN'):
            goal=z['target'];s=dec['F']
            base=dict(dataset=d,target=goal)
            out=dict(**base,tier=dec['tier'],s=s,bits=(4+(12*s[0]+4*s[1])/sum(s)) if s else None)
            for k,x in obs.items():
                allpoints.append(dict(**base,path=k,passed=passes(x,goal),**(simple(x[0]) if x else {})))
                if x:
                    for field in ('C','R','qps','recall','scans','bytes','U','A','S'):
                        out[k+'_'+field]=x[0].get(field)
                    out[k+'_rmse']=grids[k][x[0]['C'],x[0]['R']].get('rmse')
            for pair in ('FN','FQ','SQ','FS'):
                append_pair(out,obs[pair[0]],obs[pair[1]],goal,pair)
            data=next(t for t in locked(d+'/BUILD_1')['rows'] if t['path']=='F')
            size=data['bytes']
            out.update(absolute=passes(obs['F'],goal),mib=size/2**20 if size else None,
                mem_ratio=size/cap if size else None,budget_ok=data['budget_ok'],migration=out.get('FQ_ratio',0)>=.95,
                stable=out.get('FN_lo',0)>1)
            main.append(out)
        for j in range(1,6):
            build=next(r for r in locked(d+f'/BUILD_{j}')['rows'] if r['path']=='F')
            rr=[]
            for z,obs in observations(d,f'R{j}'):
                goal=z['target'];s=build['s']
                row=dict(dataset=d,trial=j,target=goal,s=s,tier=build['selection']['tier'],bytes=build['bytes'],
                    budget_ok=build['budget_ok'],scope='full' if z['full'] else 'neighborhood',observed=z['count'],max_F=z['max_F'],
                    reference=z['ref'],absolute=passes(obs['F'],goal) and build['budget_ok'])
                for k,v in obs.items():
                    if v:
                        row.update({k+'_'+p:v[0][p] for p in ('C','R','recall','qps')})
                        ret.append(dict(dataset=d,trial=j,target=goal,path=k,**simple(v[0])))
                append_pair(row,obs['F'],obs['paired_ref'],goal,'keep')
                row['joint']=row['absolute'] and row.get('keep_ratio',0)>=.9
                rr.append(row);rebuild.append(row)
            passed=all(x['absolute'] for x in rr)
            stability.append(dict(dataset=d,trial=j,complete=passed,joint=all(x['joint'] for x in rr),s=build['s'],
                                  tier=build['selection']['tier'],within_B0=bool(build['bytes'] and build['bytes']<=cap)))
            alerts.append(dict(dataset=d,trial=j,flag=build['shadow'],wrong_release=build['selection']['tier']==1 and not passed,
                extra_flag_s=build['shadow_flag_s'],max_C=max((p[1] for p in build['selection']['decision'].get('proxy',[])),default=None)))
        for file in sorted((OUT/d).rglob('*.json')):
            if 'timing_s' not in file.read_text()[:400]:continue
            data=read(file)
            if 'timing_s' in data:sweeps.append(dict(dataset=d,file=str(file.relative_to(OUT)),n=len(data['rows']),seconds=data['timing_s'],
                                                    paired='_PAIRED' in file.stem))
    main.sort(key=lambda r:(r['bits'] or 99,r['dataset'],r['target']))
    for name,rows in [('MAIN',main),('PAIRED',allpoints),('GRID',curves),('SAME_PARAMETERS',same),('ROUTES',route),
        ('REBUILD_75',rebuild),('REBUILD_PAIRED',ret),('STABILITY',stability),('SHADOW',alerts),('SWEEP_COST',sweeps)]:write(name,rows)
    return main,rebuild,stability
if __name__=='__main__':construction()
