"""Post-lock comparisons. No model or test arrays are read by these joins."""
from .collect import *

def contrasts():
    fixed=[];stages=[];cost=[];review=[];seeds=[]
    for d in DATASETS:
        diag=locked(d+'/DIAG')
        x,y=(diag[m] for m in 'XY')
        for a,b in zip(x['control'],y['control'],strict=True):
            assert all(a[k]==b[k] for k in ('s','C','R','L','bytes'))
            row=dict(dataset=d,s=a['s'],C=a['C'],R=a['R'],bytes=a['bytes'])
            for k in ('U','A','S','recall','scans','qps','rmse'):
                row['X_'+k]=a[k];row['Y_'+k]=b[k]
                row['delta_'+k]=b[k]-a[k]
            fixed.append(row)
        for arm,v in diag.items():
            if arm=='rerank':continue
            for goal in TARGETS[d]:
                for kind in ('route','control'):
                    key='U' if kind=='route' else 'recall'
                    points=[r for r in v[kind] if r[key]>=goal]
                    z=min(points,key=lambda r:(r['scans'],r['C']),default={})
                    f=max(points,key=lambda r:r['qps'],default={}) if kind=='control' else {}
                    cost.append(dict(dataset=d,arm=arm,target=goal,scope=kind,probes=len(v[kind]),
                        min_M=z.get('scans'),C=z.get('C'),R=z.get('R'),quality=z.get(key),
                        fastest_M=f.get('scans'),fast_C=f.get('C'),fast_R=f.get('R'),fast_qps=f.get('qps')))
        for j,seed in enumerate(SEEDS,1):
            t=locked(d+f'/BUILD_{j}')
            paths={r['path']:r for r in t['rows']}
            p=paths['P'];f=paths.get('F',p)
            assert p['part']['initial']==f['part']['initial']
            seeds.append(dict(dataset=d,seed=seed,common_initial=p['part']['initial'],
                     changed_partition=p['labels']!=f['labels'],P_shape=p['s'],F_shape=f['s'],
                     train_saved_s=f['part']['train_time']-p['part']['train_time'],
                     P_complete=p['ready'],F_complete=f['ready']))
            rv=p['review'];s=p['log']['decision']['s']
            plan=locked(d+f'/T{j}_PLAN')
            for row in plan['grid']:
                u,l,g,r=[row[k] for k in ('U','A','S','recall')]
                stages.append(dict(dataset=d,seed=seed,s=row['s'],C=row['C'],R=row['R'],M=row['scans'],
                            route=1-u,local=u-l,merge=l-g,rank=g-r,total=1-r))
            for g in TARGETS[d]:
                rec=dict(dataset=d,seed=seed,target=g,decision=rv['status'],original=s,selected=p['s'],
                    tier=p['log']['tier'],seconds=rv['seconds'])
                for k in ['plan_s','sample_s','gt_s','replay_s']:rec[k]=rv.get(k)
                for k in ['route','project','scan','merge']:rec[k]=rv.get('prefix',{}).get(k)
                for i,h in enumerate(rv.get('results',[])):
                    conf=next(a for a in rv['plan'] if a['target']==g and a['s']==h['s'])
                    est=[a for a in h['rows'] if [a['C'],a['R']] in conf['points']]
                    real=[a for a in plan['grid'] if a['s']==h['s']]
                    m='original_' if not i else 'neighbor_'
                    rec[m+'encoded_fraction']=h['fraction']
                    rec[m+'base_max']=max(v['F'] for v in est)
                    rec[m+'formal_observed_max']=max((v['recall'] for v in real),default=None)
                    rec[m+'observations']=len(real)
                    rec[m+'comparable_points']=sum([v['C'],v['R']] in conf['points'] for v in real)
                review.append(rec)
    for k,rs in [('FIXED_XY',fixed),('STAGE_LOSSES',stages),('ROUTE_CONTROL_ACCESS',cost),
                 ('SEED_REVIEW',review),('SEED_PAIRS',seeds)]:write(k,rs)
