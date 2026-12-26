"""Aggregate from locked, integer-workpoint observations only."""
from .formal75 import *
def rowstats(x):
    x=np.array(x);s=stats(x);return dict(**s,iqr=s['q75']-s['q25'])
def ci(x):
    x=np.asarray(x);ids=np.random.default_rng(100).integers(0,len(x),(2000,len(x)))
    a,b=np.percentile(np.median(x[ids],1),[2.5,97.5])
    return dict(median=np.median(x),low=a,high=b)
def builds():
    summary=[];samples=[]
    for d in DATASETS:
        if not (OUT/d/'BUILD_5.json').exists():continue
        runs=[]
        for j in range(1,6):
            v=lock75(d+f'/BUILD_{j}')
            by={p['way']:p for p in v['paths']}
            a=by['auto'];old=by['cuVS'];m=by.get('manual',{})
            assert a['ready']==bool(m) and (not m or a['s']==m['s'])
            if a['ready']:assert a['resident']==m['resident']
            sample=dict(dataset=d,trial=j,s=a['s'],ready=a['ready'],order=','.join(by),cuVS=old['seconds'],automatic=a['seconds'],
                    manual=m.get('seconds'),ratio=a['seconds']/old['seconds'] if a['ready'] else None,
                    net=a['seconds']-m['seconds'] if m else None,selector=a['selection']['seconds'],resident=a.get('resident'),cap=old['resident'],
                    peak=a['peak']['nvml_peak_mib'],manual_peak=m.get('peak',{}).get('nvml_peak_mib'),cuVS_peak=old['peak']['nvml_peak_mib'],
                    partition=a['labels'],state=a['state_hash'],uuid=v['uuid'])
            samples.append(sample);runs.append(sample)
        valid=[a for a in runs if a['ready']]
        stats0=dict(dataset=d,ready=len(valid),peak=max(a['peak'] for a in runs))
        for name in ('automatic','cuVS','manual','selector','net','ratio'):
            values=[x[name] for x in (runs if name in ('automatic','cuVS','selector') else valid)]
            if values:
                stats0.update({name+'_'+k:v for k,v in dict(**rowstats(values),low=ci(values)['low'],high=ci(values)['high']).items()})
        for n in [1.,1.1]:stats0['pass_'+str(n)]=bool(len(valid)==5 and stats0['ratio_median']<=n)
        summary.append(stats0)
    csv_write(OUT/'BUILD_TRIALS.csv',samples);csv_write(OUT/'BUILD_SUMMARY.csv',summary)
    return summary
def frozen(d):
    plan=lock75(d+'/RETEST')
    pool=getpool(d)
    batch=lock75(d+'/INPUT')['batch'];cap=lock75(d+'/INPUT')['meta']['cap_bytes']
    data=read(OUT/d/'PAIRED.json')
    hits=np.load(CACHE/d/'PAIRED.npz')['hits']
    assert ah(hits)==data['hits_hash']
    obs={p.key(x):(x,h) for x,h in zip(data['points'],hits,strict=True)}
    rows=[]
    for a in plan['requests']:
        g=a['target'];pct=a['budget']
        pts={n:(tuple(v[0]),v[1],v[2]) if v else None for n,v in a['points'].items()}
        for method,k in pts.items():
            s=a['choices'][method]
            item=dict(dataset=d,budget=pct,target=g,method=method,s=s,cap_bytes=cap,upper=a['upper'],old_upper=a['old_upper'])
            if s:
                b=resident(lock75(d+'/INPUT')['meta'],s)
                item.update(bits=config(s)['average_bits'],bytes=b,mib=b/2**20,mem_ratio=b/cap)
                assert b<=cap*pct//100
            if not k:
                item['status']='NO_REFERENCE' if method in ('reference','original') else 'REJECT' if s is None else 'UNREACHABLE'
                rows.append(item);continue
            z,h=obs[k]
            assert z['bytes']==pool[k]['bytes']
            item.update(C=k[1],R=k[2],recall=z['recall'],qps=z['qps'],timing_iqr=z['q75']-z['q25'],rmse=pool[k]['rmse'],grid_qps=pool[k]['qps'],bytes=z['bytes'])
            if z['recall']<g:item['status']='RECALL_FAIL'
            else:
                for n,prefix in [('reference','ret'),('original','old'),('cuVS','speed')]:
                    if not pts[n]:continue
                    x,h0=obs[pts[n]]
                    if x['recall']<g:continue
                    speed=p.paired(np.mean(x['raw'],1),np.mean(z['raw'],1))
                    y=(h.astype('f8')-h0)*10
                    rng=np.random.default_rng(100)
                    if not np.any(y):lo=hi=0.
                    else:
                        dist=np.concatenate([y[rng.integers(0,len(y),(100,len(y)))].mean(1) for _ in range(20)])
                        lo,hi=np.percentile(dist,[2.5,97.5])
                    item.update({prefix+'_'+k1:v for k1,v in dict(**speed,delta_pp=y.mean(),delta_lo=lo,delta_hi=hi).items()})
                item['status']='NO_REFERENCE' if 'ret_ratio' not in item else 'PASS' if item['ret_ratio']>=.9 else 'SPEED_FAIL'
            rows.append(item)
    return rows
def readfresh(d,j):
    pool={}
    for path in sorted((OUT/d/f'fresh_{j}').glob('*.json')):
        z=read(path)
        for x in z['points']:pool[p.key(x)]=x
    return pool
def evaluate_fresh(d,j,frozen_pool):
    i=lock75(d+'/INPUT');cap=i['meta']['cap_bytes']*120//100
    root=lock75(d+f'/BUILD_{j}')
    a=next(v for v in root['paths'] if v['way']=='auto')
    dec=lock75(d+'/DECISIONS')
    pool=readfresh(d,j)
    goals=i['targets']
    refs,_,_=reference(pool,goals,cap)
    ref=next(v['choices']['reference'] for v in lock75(d+'/RETEST')['requests'] if v['budget']==120)
    hist=p7.locked('SELECTOR_LOCK')['choices'][d]['120']['s']
    shapes0=dict(main=a['s'],p7=a['p7']['s'],reference=ref)
    rows=[]
    for name,s in shapes0.items():
        if s:assert any(k[0]==tuple(s) for k in pool)
        anchor=dict(main=dec['choices']['120'][dec['main']]['s'],p7=hist,reference=ref)[name]
        for g in goals:
            row=dict(dataset=d,trial=j,target=g,method=name,s=s,changed=s!=anchor,ref=refs,byte_limit=cap)
            if not s:
                rows.append(dict(**row,passed=False,status='REJECT'));continue
            b=resident(i['meta'],s)
            choose=best(pool,s,g);key=choose or max((k for k in pool if k[0]==tuple(s)),key=lambda k:pool[k]['recall'])
            x=pool[key]
            assert x['bytes']==b
            row.update(C=key[1],R=key[2],recall=x['recall'],max_recall=max(v['recall'] for k,v in pool.items() if k[0]==tuple(s)),
                       bytes=b,passed=bool(choose and b<=cap),qps=x['qps'] if choose else None,**{n:x[n] for n in ('U','A','S','route_loss','local_loss','merge_loss','rerank_loss')})
            base=best(pool,refs,g)
            if base and choose:row['retention']=x['qps']/pool[base]['qps']
            if name=='p7':
                pt=next(pt for pt in a['p7']['points'] if pt['target']==g)
                y=pool[tuple(s),pt['C'],pt['R']]
                row.update(direct_C=pt['C'],direct_R=pt['R'],direct=y['recall'],direct_fail=y['recall']<g,recovered=bool(y['recall']<g and choose))
            m=best(frozen_pool,s,g)
            if m:row.update(transfer_C=m[1],transfer_R=m[2],transfer_recall=pool[m]['recall'])
            alt=any(v['recall']>=g and k[0]!=tuple(s) for k,v in pool.items())
            row['status']='PASS' if row['passed'] else 'OVER_CAP' if b>cap else 'ALTERNATIVE_REACHES' if alt else 'POOL_UNREACHABLE'
            rows.append(row)
    return rows
def summary(targets):
    out=[]
    for pct in (100,120):
        for method in ('A','B','main','p7'):
            r=[x for x in targets if x['budget']==pct and x['method']==method]
            def allpass(f):
                return sum(all(f(z) for z in r if group(z['dataset'])==g) for g in set(group(z['dataset']) for z in r))
            ok=lambda z:z['status']=='PASS'
            out.append(dict(budget=pct,method=method,instances=len(r),selected=sum(bool(x['s']) for x in r),reached=sum(x.get('recall',0)>=x['target'] for x in r),
                passed=sum(map(ok,r)),pass95=sum(z.get('ret_ratio',0)>=.95 for z in r),datasets=allpass(ok),
                same_memory=allpass(lambda z:ok(z) and z['bytes']<=z['cap_bytes']),same_memory_only=allpass(lambda z:bool(z['s']) and z['bytes']<=z['cap_bytes'])))
    return out
def analyze():
    builds()
    frozen_rows=[];fresh_rows=[];bytrial=[];gridrows=[]
    for d in DATASETS:
        if not (OUT/d/'formal75.done').exists():continue
        frozen_rows+=frozen(d)
        pool=getpool(d)
        gridrows.extend(dict(dataset=d,source='P7' if k in prior else 'P7.5',**{a:b for a,b in x.items() if a!='raw'}) for prior in [set(p.curve(d))] for k,x in pool.items())
        for j in range(1,6):
            rows=evaluate_fresh(d,j,pool);fresh_rows+=rows
            for name in ('main','p7','reference'):
                current=[x for x in rows if x['method']==name]
                bytrial.append(dict(dataset=d,trial=j,method=name,s=current[0]['s'],changed=current[0]['changed'],passed=all(x['passed'] for x in current),n_pass=sum(x['passed'] for x in current),n=len(current)))
    if frozen_rows:
        for k,v in dict(TARGETS=frozen_rows,FRESH_TARGETS=fresh_rows,FRESH_TRIALS=bytrial,GRID=gridrows,SUMMARY=summary(frozen_rows)).items():csv_write(OUT/(k+'.csv'),v)
if __name__=='__main__':analyze()
