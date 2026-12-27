"""Cross-check costs, provenance and selected operating points."""
from .tables import *
def rows(name):
    with (OUT/(name+'.csv')).open() as f:return list(csv.DictReader(f))

def historical_flag():
    r=locked('LAION_S102/SHADOW')['historical']
    orig=next(x for x in previous.lock75('LAION_S102/BUILD_3')['paths'] if x['way']=='auto')
    assert r['state']==orig['state_hash']
    assert r['decision']==orig['selection']['decision']
    z=r['trace'][0]['history'][-1]
    t=[a for a in z['replay'] if a['s']==r['decision']['s'] and [a['C'],a['R']]==r['decision']['proxy'][-1][1:]]
    assert len(t)==1
    return dict(original_python_comparison=r['reproduced'],json_equality=True,reason='runtime tuple versus archived JSON list',
        decision=r['decision'],margin_pp=(t[0]['F']-.97)*100,replay=t[0],state=r['state'])

def diagnostics():
    st=[];eq=[];changes=[];volatile=[];evt=[];decisions=[]
    for d in DATASETS:
        a,b=(locked(d+'/ROUTE_'+k) for k in 'QF')
        for q,f in zip(a['rows'],b['rows']):
            assert q['C']==f['C']
            ceiling=[p for p in b['rows'] if p['scans']<=q['scans']]
            best=max(ceiling,key=lambda p:(p['U'],-p['scans']),default={})
            eq.append(dict(dataset=d,C=q['C'],Q_rows=q['scans'],F_rows=f['scans'],Q_U=q['U'],F_U=f['U'],
                delta_pp=100*(f['U']-q['U']),matched_budget_F_C=best.get('C'),matched_rows=best.get('scans'),
                matched_U=best.get('U'),exact_rows=best.get('scans')==q['scans']))
        for tag,data in zip('QF',(a,b)):
            s=locked('SELECTOR_LOCK')['decisions'][d][tag]
            st.append(dict(dataset=d,path=tag,s=s,empty=data['empty'],sizes=data['sizes'],cv=data['cv'],
                residual=data['residual'],norm=data['norm_range'],E1=data['E1'][s[0]-1],E2=data['E2'][s[0]-1]))
        for r in locked(d+'/N_GRID')['rows']+locked(d+'/MAIN_PAIRED')['rows']:
            if r['partition']=='N':
                volatile.append(dict(dataset=d,C=r['C'],recall=r['recall'],hashes=r['id_hash'],hits=r['repeat_hits'],
                    different_ids=len(set(r['id_hash']))>1,changed_queries=max(r['repeat_changed'])))
        for z,obs in observations(d,'MAIN'):
            for k,p in obs.items():
                if p and p[0]['event_ms']:
                    r=p[0];evt.append(dict(dataset=d,target=z['target'],path=k,C=r['C'],R=r['R'],s=r['s'],**r['event_ms']))
        n=locked(d+'/NATIVE')
        for j in range(1,6):
            trial=locked(d+f'/BUILD_{j}')
            by={r['path']:r for r in trial['rows']}
            for p in 'FQ':
                r=by[p];z=r['selection']
                for tn,t in enumerate(z['tiers'],1):
                    for it,v in enumerate(t['visits'],1):
                        decisions.append(dict(dataset=d,trial=j,path=p,tier=tn,cap=t['cap'],tier_s=t['seconds'],iteration=it,**v))
            changes.append(dict(dataset=d,trial=j,N_labels=by['N']['labels'],Q_labels=by['Q']['labels'],
                identical=by['N']['labels']==by['Q']['labels'],same_as_export=n['labels']==by['N']['labels'],
                export_id_differences=n['roundtrip_id_mismatch'],
                F_same_as_first=by['F']['hashes']==next(r for r in locked(d+'/BUILD_1')['rows'] if r['path']=='F')['hashes']))
    for k,r in [('ROUTE_MATCH',eq),('PARTITIONS',st),('N_REPEAT',volatile),('QUERY_EVENTS',evt),('INDEX_CHECK',changes),
                ('DEEP_EVENTS',locked('DEEP256/EVENTS')['rows']),('CALIBRATION',decisions)]:write(k,r)
    dump(OUT/'SHADOW_RECHECK.json',historical_flag())

def grades(main,rebuild,stability,build):
    bysplit=[]
    for d in DATASETS:
        m=[r for r in main if r['dataset']==d];r=[x for x in rebuild if x['dataset']==d]
        s=[x for x in stability if x['dataset']==d];b=next(x for x in build if x['dataset']==d)
        assert len(m)==len(TARGETS[d]) and len(r)==5*len(m) and len(s)==5
        ok=all(x['migration'] and x['absolute'] for x in m)
        fits=m[0]['mem_ratio']<=1
        bysplit.append(dict(dataset=d,targets=len(m),absolute=sum(x['absolute'] for x in m),
            migration=sum(x['migration'] for x in m),all_queries=ok,space_only=fits,space_query=fits and ok,
            stable=sum(x['stable'] for x in m),retest_goals=len(r),rebuilt=sum(x['absolute'] for x in r),
            retained=sum(x['joint'] for x in r),complete=sum(x['complete'] for x in s),
            min_ratio=min((x.get('keep_ratio',0) for x in r)),build=b['pass110'],build_stable=b['stable']))
    write('BY_SPLIT',bysplit)
    byset=[]
    for ds in ('DEEP256','DBPEDIA','GIST','COHERE','LAION'):
        scope=[r for r in bysplit if r['dataset'].startswith(ds)]
        totals={k:sum(r[k] for r in scope) for k in ('targets','absolute','migration','stable','retest_goals','rebuilt','retained','complete')}
        byset.append(dict(dataset=ds,**totals,absolute_rate=totals['rebuilt']/totals['retest_goals'],
              joint_rate=totals['retained']/totals['retest_goals'],
              **{k:all(x[k] for x in scope) for k in ('space_only','space_query','all_queries','build','build_stable')}))
    write('BY_DATASET',byset)
    counts=dict(absolute=sum(x['absolute'] for x in main),migration=sum(x['migration'] for x in main),
        migration100=sum(x.get('FQ_ratio',0)>=1 for x in main),stable=sum(x['stable'] for x in main),
        Bmax=sum(x['budget_ok'] for x in main),space_only=sum(x['space_only'] for x in byset),
        space_query=sum(x['space_query'] for x in byset),rebuild=sum(x['absolute'] for x in rebuild),
        equal_weight_absolute=np.mean([x['absolute_rate'] for x in byset]),equal_weight_joint=np.mean([x['joint_rate'] for x in byset]),
        joint=sum(x['joint'] for x in rebuild),complete=sum(x['complete'] for x in stability),
        build110=sum(x['pass110'] for x in build),build100=sum(x['F_N_median']<=1 for x in build),
        build_stable=sum(x['stable'] for x in build))
    dump(OUT/'COUNTS.json',counts)
    return counts
