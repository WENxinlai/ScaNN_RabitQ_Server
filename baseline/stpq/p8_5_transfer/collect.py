"""Generate machine-readable tables from sealed worker outputs."""
from .core import *
from baseline.stpq.p8_system.tables import dist,matched,time_ci,passes
def write(k,rows):
    if rows:csv_write(OUT/(k+'.csv'),rows)

def observed(d,j):
    stem=d+f'/T{j}_PAIRED'
    z=locked(stem);by={}
    if z['rows']:
        with np.load(CACHE/(stem+'.npz')) as a:h=a['hits']
        assert ah(h)==z['hits_hash']
        for r,hits in zip(z['rows'],h,strict=True):
            assert r['hit_total']==hits.sum()
            by[tuple(r['s']),r['C'],r['R']]=r,hits
    return by

def development():
    times=[];traces=[];reviews=[];dec=[];pair=[]
    for d in DATASETS:
        dev=locked(d+'/DEV')
        for mode in 'XY':
            x=dev[mode];base=x['log'];r=x['review']
            times.append(dict(dataset=d,mode=mode,parts=x['parts'],median=np.median(x['parts']),
                **x['part'],pca_s=x['pca_s'],V2_shape=base['decision']['s'],tier=base['tier'],
                V2_s=base['seconds'],checked_s=r['seconds'],V2R_shape=r['s'],status=r['status'],
                state=x['state_hash'],ids=base['times']['ids'],init=base['times']['sample'],exact=base['times']['exact']))
            for l,t in enumerate(base['tiers'],1):
                for visit,h in zip(t['visits'],t['history'],strict=True):
                    traces.append(dict(dataset=d,mode=mode,tier=l,window=visit['window'],maxC=visit['maxC'],
                            kept=h['keep'],replayed=h['selection'],before=h['no_replay']['s'],after=h['decision']['s'],
                            **{k:visit[k] for k in ['project','scan','merge','replay','encoded']}))
            if 'results' not in r:continue
            for z in r['results']:
                for w in z['rows']:
                    reviews.append(dict(dataset=d,mode=mode,status=r['status'],encoded=z['encoded'],
                        fraction=z['fraction'],**{k:v for k,v in w.items() if k!='hits'}))
            for w in r['first_pred']:dec.append(dict(dataset=d,mode=mode,**w))
            for goal in TARGETS[d]:
                hits=[];pts=[]
                for rec in r['results']:
                    plan=next(t for t in r['plan'] if t['s']==rec['s'] and t['target']==goal)
                    vals=[a for a in rec['rows'] if [a['C'],a['R']] in plan['points']]
                    # A failed goal has no qualifying point. Descriptive max only.
                    b=min(vals,key=lambda v:(v['F']<goal,0 if v['F']>=goal else -v['F'],v['cost'],v['C'],v['R']))
                    pts.append([b['C'],b['R'],b['F'],b['cost']]);hits.append(np.asarray(b['hits']))
                delta=(hits[1]-hits[0])*10.
                lo,hi=np.quantile(np.random.default_rng(100).choice(delta,(2000,len(delta))).mean(1),[.025,.975])
                pair.append(dict(dataset=d,mode=mode,target=goal,orig=pts[0],neighbor=pts[1],
                           added=int((delta>0).sum()),lost=int((delta<0).sum()),change_pp=delta.mean(),lo=lo,hi=hi))
    for name,data in [('DEVELOPMENT',times),('WINDOWS',traces),('REVIEW',reviews),('MODEL_POINTS',dec),('BASE_PAIRED',pair)]:write(name,data)

def construction():
    rows=[];by=[];mem=[];states=[]
    for d in DATASETS:
        data=[]
        for j in range(1,6):
            t=locked(d+f'/BUILD_{j}');paths={v['path']:v for v in t['rows']}
            r=dict(dataset=d,j=j,seed=t['seed'],order=''.join(paths),uuid=t['uuid'])
            if t['alias_F']:paths['F']=paths['P']
            for k,v in paths.items():
                r[k]=v['seconds'];r[k+'_ready']=v['ready']
                mem.append(dict(dataset=d,j=j,path=k,bytes=v['bytes'],**v['inventory'],**v['peak']))
                if k=='N':continue
                z=v['log'];vis=[q for tier in z['tiers'] for q in tier['visits']]
                parts=dict(v['part'],V2=z['seconds'],review=v['review']['seconds'],exact=z['times'].get('exact'),
                        **{a:sum(u[a] for u in vis) for a in ['project','scan','merge','replay']})
                r.update({k+'_'+a:b for a,b in parts.items()})
                states.append(dict(dataset=d,seed=t['seed'],method=k,shape=v['s'],tier=z['tier'],original=z['decision']['s'],
                        status=v['review']['status'],**{a:v.get(a) for a in ('bytes','labels','centers','pca','state_hash')}))
            if r['P_ready'] and r['N_ready']:
                r['P_N']=r['P']/r['N']
            if r['P_ready'] and r['F_ready']:
                r.update(P_F=r['P']/r['F'],saved=r['F']-r['P'],
                         train_saved=r['F_train_time']-r['P_train_time'],partition_saved=r['F_partition_s']-r['P_partition_s'])
            data.append(r)
        rows.extend(data)
        item={'dataset':d}
        for k in ['N','P','F','P_N','P_F','saved','train_saved','partition_saved','P_review','P_V2','P_partition_s','F_partition_s','P_pca_s','P_encoding_s']:
            v=[r[k] for r in data if k in r and (k not in ('P','F') or r[k+'_ready'])]
            if not v:continue
            ci=time_ci(v)
            item.update({k+'_'+u:w for u,w in dict(**dist(v),lo=ci[0],hi=ci[1],pairs=len(v)).items()})
        item.update(completed_P=sum(r['P_ready'] for r in data),completed_F=sum(r['F_ready'] for r in data))
        for kind in ['P_review','P_N','P_F','saved']:
            q=[v[kind] for v in data if kind in v and (kind!='P_review' or v[kind]>0)]
            if q:item[kind+'_conditional']=np.median(q)
            item[kind+'_nonmissing']=len(q)
        item.update(pass110=item.get('P_N_median',2)<=1.1 and item['P_N_pairs']==5,
                    pass105=item.get('P_N_median',2)<=1.05 and item['P_N_pairs']==5,
                    stable=item.get('P_N_hi',2)<1 and item['P_N_pairs']==5)
        by.append(item)
    write('BUILD_TRIALS',rows);write('BUILD_SUMMARY',by);write('MEMORY',mem);write('STATES',states)
    return by

def scan():
    rows=[];instances=[];curves=[];paired=[];part=[];ctrl=[];diag=[];routes=[]
    for d in DATASETS:
        i=locked(d+'/INPUT')['input'];cap=i['meta']['cap_bytes']
        dg=locked(d+'/DIAG')
        for mode in 'XY':
            src='P8' if dg[mode]['p8_match'] else 'P8.5'
            routes.extend(dict(dataset=d,mode=mode,source=src,**x) for x in dg[mode]['route'])
            for x in dg[mode]['control']:
                ctrl.append(dict(dataset=d,mode=mode,source=src,**{k:v for k,v in x.items() if k!='raw'}))
        diag.extend(dict(dataset=d,**x,pre_loss=1-x['S'],rank_loss=x['S']-x['recall']) for x in dg.get('rerank',[]))
        for j,seed in enumerate(SEEDS,1):
            plan=locked(d+f'/T{j}_PLAN')
            by=observed(d,j)
            pathrow=next(x for x in locked(d+f'/BUILD_{j}')['rows'] if x['path']=='P')
            size=pathrow['bytes'];shape=pathrow['s'];bits=config(shape)['average_bits'] if shape else None
            scope='full' if j==1 else 'extended' if plan['expanded'] else 'limited'
            common=dict(dataset=d,seed=seed,scope=scope)
            for x in plan['grid']:curves.append(dict(**common,**x))
            for x,_ in by.values():paired.append(dict(**common,**x))
            obs=[]
            for req,first in zip(plan['final'],plan['initial'],strict=True):
                goal=req['target']
                a0=dict(**common,target=goal,shape=shape,tier=pathrow['log']['tier'],bits=bits,
                        bytes=size,relative=size/cap if size else None,B0_ok=size is not None and size<=cap,
                        Bmax_ok=size is not None and size<=6*cap//5,discovery=req['ratio'],initial_ratio=first['ratio'],
                        initial_reachable=bool(first['selected']['P']))
                pts={k:by.get((tuple(p[0]),p[1],p[2])) if p else None for k,p in req['selected'].items()}
                for k in ['P','ref','N']:
                    if pts.get(k):
                        a0.update({k+'_'+name:pts[k][0].get(name) for name in ['s','C','R','recall','qps','scans','U','A','S']})
                a0['absolute']=passes(pts['P'],goal)
                for k in ['ref','N']:
                    if a0['absolute'] and passes(pts.get(k),goal):
                        a0.update({k+'_'+u:y for u,y in matched(pts['P'],pts[k]).items()})
                a0['joint']=a0['Bmax_ok'] and a0.get('ref_ratio',0)>=.9
                a0['status']=('REJECT' if not shape else 'OVER_BUDGET' if not a0['Bmax_ok'] else
                     'RETEST_FAIL' if not a0['absolute'] and pts['P'] else 'OBSERVED_MISS' if not a0['absolute'] else
                     'NO_REFERENCE' if 'ref_ratio' not in a0 else 'PASS' if a0['joint'] else 'LOW_RETENTION')
                obs.append(a0)
            rows.extend(obs)
            instances.append(dict(**common,shape=shape,bytes=size,ratio=size/cap if size else None,
                tier=pathrow['log']['tier'],review=pathrow['review']['status'],state=pathrow['state_hash'],points=plan['count'],
                absolute=sum(v['absolute'] for v in obs),joint=sum(v['joint'] for v in obs),
                complete=all(v['absolute'] and v['Bmax_ok'] for v in obs)))
    for name,data in [('REQUESTS_75',rows),('MAIN',[v for v in rows if v['seed']==100]),
              ('INSTANCES_35',instances),('GRID',curves),('PAIRED',paired),('ROUTES',routes),('CONTROL',ctrl),('EQUAL_BYTES',diag)]:write(name,data)
    return rows,instances
