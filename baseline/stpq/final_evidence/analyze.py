"""Join the two approved supplements with existing data, keeping sessions separate."""
from .common import *
from .offline import verify_slots,unpack,paired,prefix
from fractions import Fraction
import ast
def target_test(x,t):
    return bool(x and x['positive'] and x['tp']+x['fp'] and 1000*x['tp']>=999*(x['tp']+x['fp'])
                and Fraction(x['tp'],x['positive'])>=Fraction(str(t)))
def median_ratio(n,p):
    n,p=np.asarray(n),np.asarray(p)
    rng=np.random.default_rng(100)
    idx=rng.integers(0,len(n),(2000,len(n)))
    boot=np.median(n[idx],axis=1)/np.median(p[idx],axis=1)
    a,b=np.percentile(boot,[2.5,97.5])
    return dict(N_over_P=np.median(n)/np.median(p),ci_lo=a,ci_hi=b,
                net_s=np.median(n-p),stable=bool(a>1))
def detection():
    detail=[];summ=[];grid=[]
    for d,(tau,g,r) in WORK.items():
        meta=locked('LOCK')['C'][d];name=meta['stamp']['dataset']
        plan=locked(d+'/POINTS') if loc(d+'/POINTS').exists() else dict(status='MISSING')
        grid.extend(dict(dataset=name,source='P8-5',**v) for v in meta['native'])
        grid.extend(dict(dataset=name,source='new',**v) for v in plan.get('grid',[]))
        trials=[]
        for j in range(6):
            if not loc(d+f'/ROUND_{j}').exists():continue
            z=locked(d+f'/ROUND_{j}')
            assert z['plan']==sha(loc(d+'/POINTS'))
            for a in z['rows']:
                k=a['method'];u=plan['points'][k]
                assert (a['trial'],a['C'],a['R'])==(j,u['C'],u['R'])
                for window in ('cold','hot'):
                    metric=a.get(window,{})
                    if metric:
                        assert metric['tp']+metric['fn']==metric['positive']==locked(d+'/TEST')['positive']
                        assert metric['tp']+metric['fp']+metric['fn']+metric['tn']==10000
                    ok=target_test(metric,g)
                    rec=dict(dataset=name,method=k,trial=j,window=window,C=a['C'],R=a['R'],L=a['L'],tau=tau,target=g,
                        passed=ok,seconds=a.get(window+'_s'),**metric)
                    for field in ['s','index_bytes','gpu_verify_bytes','host_base_bytes','host_query_bytes','host_peak_kib',
                                  'labels','pca','cold_hot_disagreements','creation_return_s']:
                        rec[field]=a.get(field)
                    rec['tier']=a.get('log',{}).get('tier')
                    rec['upload_bytes']=a.get(window+'_upload_bytes')
                    rec['download_bytes']=a.get('cold_out_bytes') if window=='cold' else a.get('online',{}).get('out_bytes')
                    rec.update(a.get('peak' if window=='cold' else 'hot_peak',{}))
                    if window=='hot':
                        rec.update({k:v for k,v in a.get('online',{}).items() if k.endswith('_ms')})
                    elif k=='P':
                        rec.update(a['part']);rec.update(calibration_s=a['log']['seconds'],review_s=a['review']['seconds'])
                    detail.append(rec)
                    if j:trials.append(rec)
        for win in ['cold','hot']:
            item=dict(dataset=name,selection=meta['stamp']['calibration'],batch=10000,tau=tau,target=g,window=win,
                      discovery=plan['status'],prebuild_s=plan.get('seconds'),gt_hash=meta['gt'])
            data={}
            for k in ['P','N']:
                z=[v for v in trials if v['window']==win and v['method']==k]
                item[k+'_pass']=sum(v['passed'] for v in z);item[k+'_n']=len(z)
                v=plan.get('points',{}).get(k)
                if v:item.update({k+'_C':v['C'],k+'_R':v['R']})
                values=[v['seconds'] for v in z if v.get('seconds') and 'tp' in v]
                if not values:continue
                data[k]=values
                item.update({k+'_'+a:b for a,b in dist(values).items()})
                for a in ['positive','tp','fp','fn','recall','precision','index_bytes','gpu_verify_bytes','nvml_peak_mib','host_peak_kib']:
                    vs=[v[a] for v in z if v.get(a)!=None]
                    if vs:item[k+'_'+a+'_min']=min(vs);item[k+'_'+a+'_max']=max(vs)
            if all(item[k+'_pass']==5 for k in 'NP'):
                item.update(median_ratio(data['N'],data['P']),status='PASS')
            else:item['status']=plan['status'] if plan['status']!='READY' else 'QUALITY_FAIL_OR_MISSING'
            summ.append(item)
    table('DEDUP',summ);table('DEDUP_TRIALS',detail);table('DEDUP_DISCOVERY',grid)
    for v in summ:print(v['dataset'],v['window'],v['status'],v.get('N_over_P'))
def diagnosis():
    rows0=rows(OUT/'REQUESTS_75.csv')
    detail=[];curves=[];extra=[]
    for d in DIAG:
        for j in range(2,6):
            plan=prior.locked(d+f'/T{j}_PLAN')
            for name,shape in plan['shapes'].items():
                available=[[x['C'],x['R']] for x in plan['grid'] if x['s']==shape]
                extra.append(dict(dataset=d,seed=99+j,role=name,shape=shape,available=available,L=LK[d],expanded=plan['expanded']))
        if not loc(d+'/DONE').exists():continue
        i=prior.locked(d+'/INPUT')['input'];ref=locked(d+'/POINTS')
        z=locked(d+'/RETEST')
        with np.load(TMP/d/'RETEST.npz') as part:h=part['hits']
        assert ah(h)==z['hits_hash']
        by={key(v):(v,m) for v,m in zip(z['rows'],h,strict=True)}
        pool={}
        for point in prior.locked(d+'/T2_PLAN')['grid']:
            pool[key(point)]=dict(point,session='P8.5')
        for file in sorted((OUT/d).glob('NEW_*.json')):
            pts=locked(d+'/'+file.stem)
            with np.load(TMP/d/file.with_suffix('.npz').name) as f:hits=f['hits']
            assert ah(hits)==pts['hits_hash']
            for point,hx in zip(pts['rows'],hits,strict=True):
                verify_slots(point,1000)
                assert point['hit_total']==hx.sum() and key(point) not in pool
                pool[key(point)]=dict(point,session='new')
        assert len(pool)==153
        for p in pool.values():curves.append(dict(dataset=d,seed=101,**{k:v for k,v in p.items() if k!='raw'}))
        win,obj,scores=winner(pool,TARGETS[d],i['meta']['cap_bytes']*6//5)
        assert list(win)==ref['ref']
        for row in ref['goals']:
            g=row['target'];p=by.get(unpack(row['P']));b=by.get(unpack(row['ref']))
            for v in (p,b):
                if v:verify_slots(v[0],1000);assert v[1].sum()==v[0]['hit_total']
            x=next(v for v in rows0 if v['dataset']==d and v['seed']=='101' and float(v['target'])==g)
            m=dict(dataset=d,seed=101,target=g,scope='full diagnostic',partition=x['partition'],
                  absolute=passes(p,g),**prefix(p,'P'),**prefix(b,'ref'))
            m.update({'ref_'+k:v for k,v in paired(p,b,g).items()})
            m['joint']=m.get('ref_ratio',0)>=.9
            m['status']='PASS' if m['joint'] else 'LOW_RETENTION' if 'ref_ratio' in m else 'N/A'
            m.update(discovery_P=row['P'],discovery_ref=row['ref'],winner=win,
                    initial_ratio=x['ref_ratio'],recovered=m['joint'] and x['joint']=='False')
            detail.append(m)
            print(d,g,'transfer',x['ref_ratio'],'full',m.get('ref_ratio'),row['P'],row['ref'])
    failures=[v for v in rows0 if v['dataset'] in DATASETS[:4] and v['joint']=='False']
    assert len(failures)==10
    table('SEED_GRID',curves);table('TRANSFER_POINTS',extra);table('SEED_DIAG',failures+detail)
def main():
    from . import history
    history.equal();history.dedup();history.population()
    detection();diagnosis()
    logs=[read(p) for p in OUT.glob('*/*_exit.json')]
    table('WORKERS',logs)
    if logs:
        dump(OUT/'USAGE.json',dict(card_hours=sum(x['seconds'] for x in logs)/3600,
             elapsed_s=max(x['end'] for x in logs)-min(x['time'] for x in logs),attempts=len(logs),
             new_C=sum(v['source']=='new' for v in rows(OUT/'DEDUP_DISCOVERY.csv')),
             formal_cold=sum(v['trial']!='0' and v['window']=='cold' for v in rows(OUT/'DEDUP_TRIALS.csv')) if (OUT/'DEDUP_TRIALS.csv').exists() else 0,
             formal_hot=sum(v["trial"]!="0" and v["window"]=="hot" for v in rows(OUT/"DEDUP_TRIALS.csv")) if (OUT/"DEDUP_TRIALS.csv").exists() else 0,
             new_D=sum(v['session']=='new' for v in rows(OUT/'SEED_GRID.csv')) if (OUT/'SEED_GRID.csv').exists() else 0,
             retests=sum(len(locked(d+'/RETEST')['rows']) for d in DIAG if loc(d+'/RETEST').exists())))
if __name__=='__main__':main()
