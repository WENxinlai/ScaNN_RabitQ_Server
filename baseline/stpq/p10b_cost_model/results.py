"""Paper data from sealed results. Never choose based on retest outcomes."""
from .measure import *
from .transfer import evaluate
from .history import summarize as model_stats
from .selection import select,POLICIES

def ratio(ref,pt,g):
    if not ref or not pt or min(ref['recall'],pt['recall'])<g:return (None,)*3
    a,b=[np.mean(x['raw'],1).reshape(6,2) for x in (ref,pt)]
    ix=np.random.default_rng(100).integers(0,6,(2000,6))
    vals=np.median(a[ix],(1,2))/np.median(b[ix],(1,2))
    return np.median(a)/np.median(b),*np.quantile(vals,[.025,.975])
def audit_raw(d,r,n,phase,raw):
    times=np.array(r['raw'])
    assert times.shape==(n*2,3) and (times>0).all()
    assert np.array_equal(np.quantile(times.mean(1),[.25,.5,.75]),[r['q25'],r['median'],r['q75']])
    assert r['recall']==r['hit_total']/(10*r['batch'])
    for j,t in enumerate(times):
        raw.append(dict(dataset=d,phase=phase,s=r['s'],C=r['C'],R=r['R'],L=r['L'],cycle=1+j//2,
                    direction='reverse' if j%2 else 'forward',t1_s=t[0],t2_s=t[1],t3_s=t[2],mean_s=t.mean()))
def summarize():
    raw=[];strategies=[];grids=[];ret=[];costs=[];stages=[];quality=[];comparisons=[];stats={}
    models=locked('MODELS')
    for d in DS:
        z=state(d);goals=GOALS[d];index={tuple(x['s']):x for x in z['metrics']}
        data=reuse(d)
        dev=locked(d+'/DEVICE')['uuid']
        for path in sorted((OUT/d).glob('DISCOVERY_*.json')):
            o=locked(d+'/'+path.stem)
            assert o['uuid']==dev
            for x in o['rows']:
                audit_raw(d,x,5,'discovery',raw);data.append(x)
        lookup={key(r):r for r in data}
        assert len(data)==len(lookup)==locked('LOCK')['inputs'][d]['all_points']
        plan=locked(d+'/WINNERS')
        assert plan==json.loads(packed(choose(z,data)))
        o=locked(d+'/RETEST');assert o['uuid']==dev
        final={key(r):r for r in o['rows']}
        assert list(final)==list(map(point,plan['points']))
        stats[d]=dict(reused=len(reuse(d)),new=len(data)-len(reuse(d)),retested=len(final),
                      eval_wall_s=o['end']-o['worker_start'],uuid=dev,peak_torch_reserved=o['torch_reserved'])
        for k,x in final.items():
            audit_raw(d,x,6,'locked',raw)
            ret.append(dict(dataset=d,**{j:v for j,v in x.items() if j!='raw'},discovered=lookup[k]['recall']))
        replay={key(x):dict(x,s=tuple(x['s'])) for x in z['replay']}
        for r in data:
            x=replay.get(key(r))
            row={j:r[j] for j in ['s','C','R','L','batch','bytes','median','recall','qps','scans','source']}
            grids.append(dict(dataset=d,state=z['state'],**row))
            assert r['bytes']==index[tuple(r['s'])]['bytes']
            if x:
                costs.append(dict(dataset=d,**row,pred_M=x['scans'],reuse_factor=x['reuse'],F=x['F'],before_replay=x['pred'],
                    **{model:predict(x['x'],m) for model,m in models.items()},
                    **{k:v*w for k,v,w in zip(COLS,x['x'],models['CM-11']['weights'])}))
        true=[dict(x,F=lookup[key(x)]['recall']) for x in replay.values()]
        oracle=tuple(plan['oracle']) if plan['oracle'] else None
        for j,g in enumerate(goals):
            def fastest(s):
                a=best(data,s,g) if s else None
                return key(a) if a else None
            for s in z['pool']:
                rs=[x for x in replay.values() if list(x['s'])==s]
                quality.append(dict(dataset=d,target=g,s=s,n=len(rs),tp=sum(x['F']>=g and lookup[key(x)]['recall']>=g for x in rs),
                    fp=sum(x['F']>=g>lookup[key(x)]['recall'] for x in rs),fn=sum(x['F']<g<=lookup[key(x)]['recall'] for x in rs),
                    predicted_best=max(x['F'] for x in rs),measured_best=max(lookup[key(x)]['recall'] for x in rs),
                    measured_grid_best=max(x['recall'] for x in data if x['s']==s)))
            def direct(name):
                p=z['choices'][name];r=p['points'][j]
                return tuple(p['s']),r['C'],r['R']
            for name in POLICIES:
                pick=select({'targets':goals,'L':z['L']},index,true,models,name)
                s=pick['s']
                k=(s,*[pick['points'][j][f] for f in ('C','R')]) if s else None
                valid=[lookup[key(x)] for x in true if x['F']>=g]
                comparisons.append(dict(dataset=d,target=g,strategy=name,true_feasible_pick=k,
                       predicted_pick=direct(name),true_pick_seconds=lookup[k]['median'] if k else None,
                       true_feasible_ret=min(r['median'] for r in valid)/lookup[k]['median'] if k else None))
            for view in ['direct','retrospective']:
                def selected(name):
                    if name=='Oracle':return fastest(oracle)
                    if name=='Static-E':return fastest(z['static'])
                    return direct(name) if view=='direct' else fastest(z['choices'][name]['s'])
                for name in POLICIES+['Oracle']+(['Static-E'] if view!='direct' else []):
                    k=selected(name)
                    s=oracle if name=='Oracle' else tuple(z['static'] if name=='Static-E' else z['choices'][name]['s'])
                    x=final.get(k);pred=replay.get(k);meta=index.get(s,{})
                    upr=plan['upper'][j];upper=lookup[point(upr)] if upr else {}
                    row=dict(dataset=d,target=g,view=view,strategy=name,s=s,bits=meta.get('bits'),MiB=meta.get('bytes',0)/2**20 if s else None,
                          E=meta.get('E'),oracle=oracle,upper_point=upr,upper_discovery_QPS=upper.get('qps'),
                          status='NO_REFERENCE' if not s else 'NO_PASS_IN_GRID',L=z['L'])
                    if x:
                        stages.append(dict(dataset=d,target=g,view=view,strategy=name,s=s,C=x['C'],R=x['R'],
                            **{'pseudo_'+t:pred[t] if pred else None for t in ['U','A','S','F']},
                            real_U=x['U'],real_A=x['A'],real_S=x['S'],real_F=x['recall'],
                            first_below=next((t for t in ['U','A','S','recall'] if x[t]<g),'pass')))
                        model=name if name in MODELS else 'CM-11'
                        row.update(C=x['C'],R=x['R'],pred_model=model if pred else None,pred_recall=pred['F'] if pred else None,
                             pred_s=predict(pred['x'],models[model]) if pred else None,pred_M=pred['scans'] if pred else None,
                             discovery_recall=lookup[k]['recall'],recall=x['recall'],actual_M=x['scans'],QPS=x['qps'],
                             seconds=x['median'],q25=x['q25'],q75=x['q75'],status='PASS' if x['recall']>=g else 'FAIL')
                    for tag,other in [('retention','Oracle'),('vs11','CM-11'),('vs_error','Min-Error'),('vs_scan','Min-Scan'),('vs_compute','Min-Compute')]:
                        v,lo,hi=ratio(final.get(selected(other)),x,g)
                        row.update({tag:v,tag+'_lo':lo,tag+'_hi':hi})
                    strategies.append(row)
    assert sum(r['retested'] for r in stats.values())<=72
    assert len(grids)==564
    write('STAGE_COVERAGE',stages)
    write('RAW_TRIALS',raw);write('DISCOVERY',grids);write('RETEST',ret)
    write('STRATEGY_COMPARISON',strategies);write('FEATURE_SECONDS',costs)
    write('RECALL_FILTER',quality);write('TRUE_FEASIBLE',comparisons)
    write('DEVICE_CONTROL',evaluate(grids))
    # Only the common replay domain has both predictions and measured C/R.
    results=[]
    for d in DS:
        z=state(d)
        data=[dict(x,seconds=x['median'],s=tuple(x['s'])) for x in costs if x['dataset']==d]
        results+=model_stats(data,8,d,None,'replay')
        for g in GOALS[d]:
            ok=[x for x in data if x['recall']>=g]
            if ok:results+=model_stats(ok,8,d,g,'real_feasible')
        for k in MODELS:
            a=[x for x in strategies if x['view']=='direct' and x['dataset']==d and x['strategy']==k]
            v=[x for x in results if x['model']==k and x['dataset']==d and x['scope']=='replay'][0]
            v.update(picked=z['choices'][k]['s'],targets=len(a),passed=sum(x['status']=='PASS' for x in a),
                     same_as_CM11=z['choices'][k]['s']==z['choices']['CM-11']['s'])
    write('MODEL_REPLAY',results)
    print(stats)
    summary=[]
    for view in ['direct','retrospective']:
        for k in POLICIES+['Oracle','Static-E']:
            a=[r for r in strategies if r['view']==view and r['strategy']==k]
            if not a:continue
            passed=[r for r in a if r['status']=='PASS']
            vals=[r['retention'] for r in passed if r['retention'] is not None]
            summary.append(dict(view=view,strategy=k,targets=len(a),passed=len(passed),retention_n=len(vals),
                retention_min=min(vals,default=None),retention_median=np.median(vals) if vals else None,
                rejection_count=sum(r['s'] is None for r in a),ge90=sum(x>=.9 for x in vals)))
    write('SUMMARY',summary)
    return stats
if __name__=='__main__':summarize()
