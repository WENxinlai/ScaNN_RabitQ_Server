"""No tuning. Only compare observed target-qualified points and compatible build shapes."""
from .common import *
def calc(delta,qa,qc,batch):
    d=1/qc-1/qa
    n=None;last=None
    if d>0:
        n=max(0,math.ceil(delta/d))
        state='immediate' if not n else 'amortizes'
    elif d==0:
        state='always' if delta<=0 else 'never'
        if delta<=0:n=0
    else:
        state='initial only' if delta<=0 else 'never'
        if delta<=0:last=math.floor(delta/d)
    return dict(delta_build=delta,seconds_per_query_saved=d,state=state,first=n,
                first_full_batch=math.ceil(n/batch)*batch if n is not None else None,last=last)

def scenario(x,c,batch,samples,scope):
    base=dict(dataset=x['dataset'],target=x['target'],s=x['s'],scope=scope,batch=batch,n_pairs=len(samples))
    if not samples or not x.get('qps') or not c.get('qps') or any(float(t['recall'])<float(t['target']) for t in (x,c)):
        return dict(**base,state='N/A')
    qa=float(x['qps']);qc=float(c['qps'])
    # Paired median incremental cost, anchored at the matched native median.
    delta=float(np.median([float(r['automatic'])-float(r['cuVS']) for r in samples]))
    bc=float(np.median([float(r['cuVS']) for r in samples]))
    row=dict(**base,**calc(delta,qa,qc,batch),native_build=bc,auto_scenario_build=bc+delta,
        auto_qps=qa,native_qps=qc,C=x['C'],R=x['R'],native_C=c['C'])
    for n in (100000,1000000,10000000):
        va=bc+delta+n/qa;vc=bc+n/qc
        row.update({f'auto_{n}':va,f'native_{n}':vc,f'saved_{n}':vc-va,f'ratio_{n}':vc/va})
    return row

def report():
    b=table(OUT/'BUILD_TRIALS.csv');t=table(OUT/'TARGETS.csv');fresh=table(OUT/'FRESH_TARGETS.csv')
    index={(r['dataset'],r['method'],r['target']):r for r in t}
    compare=[];cost=[];other=[];main=[];memory=[];summary=[]
    sel=lock75('SELECTOR_LOCK')
    cal=table(OUT/'CALIBRATION_SUMMARY.csv')
    for d in DATASETS:
        dc=sel['decisions'][d];i=lock75(d+'/INPUT');cap=i['meta']['cap_bytes']
        batch=i['batch'];trial=[x for x in b if x['dataset']==d]
        chosen=dc['V2'];s=chosen['s']
        a=[x for x in t if x['dataset']==d and x['method']=='V2']
        def secs(j,m,k='seconds'):return float(next(x for x in cal if x['dataset']==d and int(x['step'])==j and x['method']==m)[k])
        z=sel['stage']
        summary.append(dict(dataset=d,serial_ms=1000*secs(0,'serial'),native_B120_ms=1000*secs(0,'V0'),
            V2_ms=1000*secs(z,'V2'),cached_ms=1000*secs(0,'V2'),replay1_ms=1000*secs(1,'V2'),
            saved_cache_ms=1000*(secs(0,'serial')-secs(0,'V2')),saved_replay_component_ms=1000*(secs(0,'V2','replay')-secs(1,'V2','replay')),
            saved_replay_wall_ms=1000*(secs(0,'V2')-secs(1,'V2')),saved_prefix_wall_ms=1000*(secs(1,'V2')-secs(z,'V2')),
            saved_vs_serial_ms=1000*(secs(0,'serial')-secs(z,'V2'))))
        for x in a:
            goal=x['target'];c=index[d,'cuVS',goal];o=index[d,'V0',goal]
            y=dict(x,tier=dc['tier'],versus_native_mib=(chosen['bytes']-cap)/2**20 if s else None,
                reference=index[d,'reference',goal]['s'],native_C=c['C'],native_qps=c['qps'],native_recall=c['recall'])
            main.append(y)
            if s:
                matched=[q for q in trial if q['s']==x['s']]
                cost.append(scenario(x,c,batch,matched,'matched shape, frozen throughput, different partition'))
            if o['s'] and s:
                qa=float(x['qps'] or 0);qo=float(o['qps'] or 0)
                valid=all(float(z['recall'] or 0)>=float(goal) for z in (x,o))
                compare.append(dict(dataset=d,target=goal,V0=o['s'],V2=x['s'],saved_mib=float(o['mib'])-float(x['mib']),
                    qps_change_pct=(qa/qo-1)*100 if valid else None,delta_ms=1000*(secs(z,'V2')-secs(0,'V0'))))
            for q in trial:
                new=next(x for x in fresh if x['dataset']==d and x['trial']==q['trial'] and x['method']=='V2' and x['target']==goal)
                other.append(dict(trial=q['trial'],**scenario(new,c,batch,[q],'same automatic build and grid, native throughput from frozen partition')))
        for q in trial:
            memory.append(dict(dataset=d,trial=q['trial'],tier=q['tier'],s=q['s'],bytes=q['resident'],native=q['cap'],budget0=cap,
                budget_max=6*cap//5,nvml_peak_mib=q['peak'],native_peak_mib=q['cuVS_peak'],manual_peak_mib=q['manual_peak']))
    main.sort(key=lambda x:(float(x['bits'] or 'inf'),x['dataset'],float(x['target'])))
    for k,v in [('MAIN',main),('MEMORY',memory),('DELTA',compare),('SAVINGS',summary),('CUMULATIVE',cost),('CUMULATIVE_FRESH',other)]:
        csv_write(OUT/(k+'.csv'),v)
if __name__=='__main__':report()
