"""Scope-preserving summaries. Never replace a miss by a different seed."""
from .collect import *
def aggregate(records,instances):
    summary=[]
    for key,sets in [(x,[x]) for x in DATASETS]+[('priority',DATASETS[:4]),('LAION',DATASETS[4:]),('all',DATASETS)]:
        for label,allowed in [('first',SEEDS[:1]),('holdout',SEEDS[1:]),('all',SEEDS)]:
            z=[r for r in records if r['dataset'] in sets and r['seed'] in allowed]
            b=[r for r in instances if r['dataset'] in sets and r['seed'] in allowed]
            rat=[r['ref_ratio'] for r in z if 'ref_ratio' in r]
            summary.append(dict(dataset=key,scope=label,n=len(z),absolute=sum(r['absolute'] for r in z),
                joint=sum(r['joint'] for r in z),n_matched=len(rat),attempts=len(b),complete=sum(r['complete'] for r in b),
                B0=sum(r['ratio'] is not None and r['ratio']<=1 for r in b),
                Bmax=sum(r['ratio'] is not None and r['ratio']<=1.2 for r in b),
                reject=sum(r['shape'] is None for r in b),extensions=sum(r['scope']=='extended' for r in b),
                worst=min(rat,default=None),median=np.median(rat) if rat else None,best=max(rat,default=None)))
    write('SUMMARY',summary)
    stats=[]
    for d in DATASETS:
        for target in TARGETS[d]:
            for name in ['P_recall','P_qps','ref_ratio','initial_ratio','relative']:
                v=[r[name] for r in records if r['dataset']==d and r['target']==target and r.get(name) is not None]
                stats.append(dict(dataset=d,target=target,metric=name,observations=len(v),
                        minimum=min(v,default=None),median=np.median(v) if v else None,maximum=max(v,default=None)))
    write('SEED_RANGES',stats)
    return summary

def resources():
    sessions=[]
    for d in DATASETS:
        for p in (OUT/d).glob('*.start'):
            stage=p.name.split('_')[0]
            start=read(p)
            done=OUT/d/(stage+'.done')
            if not done.exists():continue
            final=read(done)
            # The interrupted upload attempt stopped around 19:27:48 UTC+8.
            # Its log stops recording before shutdown. Keep estimates separate.
            approximate=start['pid']!=final['pid']
            if not approximate:
                end=final['time']
            elif 1798370679<=start['time']<1798370681 and stage=='build':
                end=1798370868
            else:
                end=(OUT/'logs'/(p.stem+'.log')).stat().st_mtime
            sessions.append(dict(dataset=d,stage=stage,**start,end=end,seconds=end-start['time'],completed=start['pid']==final['pid']))
    write('WORKERS',sessions)
    grids=readcsv(OUT/'GRID.csv');paired=readcsv(OUT/'PAIRED.csv')
    seconds=sum(locked(f'{d}/T{j}_PAIRED')['timing_s'] for d in DATASETS for j in range(1,6))
    curve=sum(locked(d+'/'+k)['timing_s'] for d in DATASETS for j in range(1,6) for k in locked(f'{d}/T{j}_PLAN')['files'])
    ctrl=readcsv(OUT/'CONTROL.csv');routes=readcsv(OUT/'ROUTES.csv')
    totals=dict(gpu_h=sum(v['seconds'] for v in sessions)/3600,
         interrupted_gpu_h=sum(v["seconds"] for v in sessions if not v["completed"])/3600,
         start=min(v['time'] for v in sessions),end=max(v['end'] for v in sessions),
         recorded_wall_h=(max(v['end'] for v in sessions)-locked('LOCK')['time'])/3600,
         sweep_seconds=curve,paired_seconds=seconds,
         first_new=sum(v['seed']=='100' and not v['origin'].startswith('control') for v in grids),
         reused_control=sum(v['origin'].startswith('control') for v in grids),
         holdout_new=sum(v['seed']!='100' for v in grids),expansion=sum(v['origin'].endswith('_more') for v in grids),
         control_new=sum(v['source']=='P8.5' for v in ctrl),control_reuse=sum(v['source']=='P8' for v in ctrl),
         route_new=sum(v['source']=='P8.5' for v in routes),route_reuse=sum(v['source']=='P8' for v in routes),
         paired=len(paired),native_reuse=91,rerank=len(readcsv(OUT/'EQUAL_BYTES.csv')))
    dump(OUT/'VOLUME.json',totals)
    return totals

def verified_trajectory():
    dr=[]
    for d in DATASETS:
        info=locked(d+'/DEV')['X']
        old=next(x for x in old8.locked(d+'/BUILD_1')['rows'] if x['path']=='F')
        for key in ('pca','centers','labels','state_hash','originals'):assert old[key]==info[key]
        assert info['log']['decision']['s']==old['s']
        for mode in 'XY':
            rec=locked(d+'/DEV')[mode]
            for n,t in enumerate(rec['log']['tiers'],1):
                for step,h in zip(t['visits'],t['history']):
                    for v in h['replay']:
                        dr.append(dict(dataset=d,training=mode,tier=n,window=step['window'],maxC=step['maxC'],**v))
    write('V2_REPLAY',dr)

def prediction_check():
    """Join only measurements at exactly the same state, split, C and R."""
    import ast
    pool={}
    for v in readcsv(P8/'GRID.csv'):
        if v['path'] not in ('S','F'):continue
        pool[v['dataset'],'X',tuple(ast.literal_eval(v['s'])),int(v['C']),int(v['R'])]=float(v['recall'])
    for d in DATASETS:
        m=locked('DECISION_LOCK')['mode']
        if locked(d+'/DEV')[m]['state_hash']!=locked('INDEX_LOCK')['decisions'][d][0]['state']:continue
        for v in locked(d+'/T1_PLAN')['grid']:
            pool[d,m,tuple(v['s']),v['C'],v['R']]=v['recall']
    tests=[];scope=[]
    for d in DATASETS:
        for mode in 'XY':
            dv=locked(d+'/DEV')[mode]
            rv=dv['review']
            for s in rv.get('results',[]):
                shape=tuple(s['s'])
                for g in TARGETS[d]:
                    check=next(z for z in rv['plan'] if z['target']==g and z['s']==s['s'])
                    for tc,r in check['points']:
                        v=next(z for z in s['rows'] if z['C']==tc and z['R']==r)
                        actual=pool.get((d,mode,shape,tc,r))
                        tests.append(dict(dataset=d,arm=mode,s=shape,selected=list(shape)==rv['s'],
                            target=g,C=tc,R=r,review=v['F'],actual=actual,
                            pred_pass=v['F']>=g,test_pass=actual>=g if actual is not None else None,
                            signed_error_pp=100*(v['F']-actual) if actual is not None else None))
        for j in range(1,6):
            a=locked(d+f'/T{j}_PLAN');z=next(v for v in locked(d+f'/BUILD_{j}')['rows'] if v['path']=='P')
            for r in a['final']:
                goal=r['target']
                for name,s in a['shapes'].items():
                    candidates=[v for v in a['grid'] if v['s']==s]
                    ok=[v for v in candidates if v['recall']>=goal]
                    fastest=min(ok,key=lambda v:(-v['qps'],v['C'],v['R']),default={})
                    minimum=min(ok,key=lambda v:(v['scans'],v['C'],v['R']),default={})
                    scope.append(dict(dataset=d,seed=SEEDS[j-1],target=goal,method=name,s=s,points=len(candidates),
                                      full=len(candidates)==len(old8.points(locked(d+'/INPUT')['input'])),
                                      max_recall=max((x['recall'] for x in candidates),default=None),
                                      min_M=minimum.get('scans'),min_C=minimum.get('C'),min_R=minimum.get('R'),
                                      fast_M=fastest.get('scans'),fast_C=fastest.get('C'),fast_R=fastest.get('R'),
                                      fast_qps=fastest.get('qps'),fast_recall=fastest.get('recall')))
    write('CHECK_VS_FORMAL',tests);write('ACCESS',scope)
