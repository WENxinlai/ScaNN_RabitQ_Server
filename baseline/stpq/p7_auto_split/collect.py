from .pair import *
import ast
def calibrations(d):
    root=OUT/d
    probe=read(root/'PROBE.json')
    cov=read(root/'VALIDATION.json')
    checks=read(root/'GT_DIAG.json')
    records=[];overlap=[]
    p5=read(P5/d/'selection/SELECTION_LOCK.json')
    for r in probe[:4]:
        samples=[a['seconds'] for a in probe[4:] if a['method']==r['method']]
        assert len(samples)==5
        for p in ['100','120']:
            ref=(p5['decisions'][p]['selected'] or {}).get('dims')
            x=(r['picks'][p] or {}).get('dims')
            records.append(dict(dataset=d,budget=int(p),method=r['method'],s=x,**stats(samples),old_match=ref==x,peak=max(a['peak'] for a in probe if a['method']==r['method'])))
        overlap.append(dict(dataset=d,method=r['method'],id_positions=r['gt_id_diff'],set_loss=checks.get(r['method'].lower(),checks['dense'] if r['method']=='Shared' else {'set_loss':0})['set_loss'],topR_overlap=r['overlap'],score_diff=r['max_score_diff']))
    full=read(root/'JOINT.json')
    for p in [100,120]:
        z=[a for a in full if a['budget']==p and a['trial']]
        assert len(z)==5
        row=dict(dataset=d,budget=p,method='joint',s=z[0]['joint']['s'],peak=max(a['peak'] for a in z),**stats([a['seconds'] for a in z]))
        for f in ['sample_grid','exact','route','project_scan','merge','model','replay']:
            row[f]=np.median([a['times'].get(f,sum(t.get(f,0) for t in a['visits'])) for a in z])
        row['Cmax']=z[0]['visits'][-1]['maxC'];records.append(row)
    return records,overlap
def sensitivity(d):
    root=OUT/d
    mat=table(root/'BIAS.csv')
    key0=lambda z:(z['probes'],z['h'],z['R'])
    ref={key0(z):float(z['S']) for z in mat if z['competition']=='full' and z['gt']=='global'}
    result=[]
    for p in [100,120]:
        cases=read(root/f'SENS_{p}.json')['cases']
        main=next(r for r in cases if r['case']=='256')
        for a in cases:
            tag=a['case'];plan=a['joint'];others=a['heldout']
            test=[z['F']>=pt['target'] for pt,z in zip(plan['points'],others) if z]
            z=dict(dataset=d,budget=p,case=tag,s=plan['s'],rejected=plan['s'] is None,changed=plan['s']!=main['joint']['s'],
                   heldout_fail=sum(not y for y in test),heldout_checked=len(test),heldout_all_pass=bool(test) and all(test) and len(test)==len(TARGETS[d]),
                   seconds=a['seconds'],saved=main['seconds']-a['seconds'],removed=a.get('removed_fraction'),effective_C64=a.get('effective_C64'))
            if tag in ['pca','200','400']:
                for pool in ['global','sub']:
                    err=np.array([float(x['S'])-ref[key0(x)] for x in mat if x['competition']==tag and x['gt']==pool])*100
                    z[pool+'_bias_pp']=err.mean();z[pool+'_max_abs_pp']=abs(err).max()
                    z[pool+'_scan64']=next(x['scans'] for x in mat if x['competition']==tag and x['gt']==pool and x['probes']=='64')
            result.append(z)
    return result
def builds(d):
    root=OUT/d
    raw=read(root/'BUILD.json');decision=locked('SELECTOR_LOCK')['choices'][d]
    out=[]
    for pct in (100,120):
        cfg=decision[str(pct)]
        ts=[{p['way']:p for p in x['paths']} for x in raw if x['trial'] and x['budget']==pct]
        assert len(ts)==5
        ok=[t for t in ts if t['auto']['ready']]
        def tm(k,sub=ts):return np.array([t[k]['seconds'] for t in sub])
        b=dict(dataset=d,budget=pct,success=len(ok),refusal=5-len(ok),cuVS=np.median(tm('cuVS')),auto_attempt=np.median(tm('auto')),calibration=np.median([t['auto']['calibration'] for t in ts]),drift=sum(t['auto']['s']!=cfg['s'] for t in ts),partition_match=sum(t['auto']['labels']==t['cuVS']['labels'] for t in ts),peak_mib=max(t['auto']['peak']['nvml_peak_mib'] for t in ts))
        for w in ['auto','manual','cuVS']:
            if w=='manual' and not ok:continue
            a=tm(w,ok if w=='manual' else ts)
            b[w+'_iqr']=np.percentile(a,75)-np.percentile(a,25)
        qa=[z for j in range(1,6) if ts[j-1]['auto']['ready'] for z in read(root/f'QA_{pct}_{j}.json')]
        b.update(qa_checks=len(qa),qa_miss=sum(z['recall']<z['target'] for z in qa))
        if ok:
            a=tm('auto',ok);y=tm('cuVS',ok);m=tm('manual',ok)
            idx=np.random.default_rng(100).integers(0,len(a),(2000,len(a)))
            ci=lambda samples:np.percentile(np.median(samples[idx],1),[2.5,97.5])
            lo,hi=ci(a/y);il,ih=ci(a-m)
            b.update(auto=np.median(a),manual=np.median(m),increment=np.median(a-m),increment_lo=il,increment_hi=ih,ratio=np.median(a/y),lo=lo,hi=hi,stable=len(ok)==5 and hi<1,passed=len(ok)==5 and np.median(a/y)<=1)
        out.append(b)
    return out
def metrics(d):
    shape=locked(d+'/BASE')
    e=np.load(shape['pca'])['eigenvalues'].astype(float)
    hw=locked('DEVICE_MODEL')['coeff']
    pool=curve(d);raw=[];summ=[];deltas=[]
    for k,z in pool.items():
        s,tc,r=k
        raw.append(dict(dataset=d,**{a:b for a,b in z.items() if a!='raw'}))
        assert np.allclose(z['median'],np.median(np.mean(z['raw'],1)),rtol=1e-7)
        assert np.isclose(z['qps'],z['batch']/z['median'],rtol=1e-6)
        if not s:continue
        h,m,t=s
        assert resident(shape['meta'],s)==z['bytes']
        assert abs(1-z['recall']-sum(z[k0] for k0 in ['route_loss','local_loss','merge_loss','rerank_loss']))<1e-9
        if tc==64 and r==128:
            E=hw['8/'+str(m)]*e[h:h+m].sum()+hw['4/'+str(t)]*e[h+m:].sum()
            summ.append(dict(dataset=d,s=s,h=h,m=m,t=t,bits=config(s)['average_bits'],E=E,E1=e[:h].sum()/e.sum(),E2=(e[:h]@e[:h])/(e@e),delta32=e[h-32:h].sum()/e.sum(),eff=e.sum()**2/(e@e),eff_norm=e.sum()**2/(e@e)/len(e),post_route=z['S']/z['U'],**{a:z[a] for a in ['rmse','U','A','S','recall','rerank_loss','scans']}))
    for pct in [100,120]:
        for x in table(OUT/d/f'REPLAY_{pct}.csv'):
            s=ast.literal_eval(x['s']);k=(s,int(x['C']),int(x['R']))
            if k not in pool:continue
            z=pool[k]
            deltas.append(dict(dataset=d,budget=pct,s=s,C=k[1],R=k[2],est_s=float(x['cost']),actual_s=z['median'],pred=float(x['pred']),replay=float(x['F']),formal=z['recall'],pred_loss=float(x['S'])-float(x['pred']),replay_loss=float(x['S'])-float(x['F']),formal_loss=z['rerank_loss']))
    return raw,summ,deltas
def aggregate(dslist=DATASETS):
    outputs={k:[] for k in ['TARGETS','BUILD_SUMMARY','CALIBRATION','EQUIVALENCE','SENSITIVITY','GRID','SPECTRUM','MODEL_CHECK']}
    for d in dslist:
        outputs['TARGETS']+=analyze(d)
        outputs['BUILD_SUMMARY']+=builds(d)
        for keys,vals in [(('CALIBRATION','EQUIVALENCE'),calibrations(d)),(('GRID','SPECTRUM','MODEL_CHECK'),metrics(d))]:
            for k,t in zip(keys,vals):outputs[k]+=t
        outputs['SENSITIVITY']+=sensitivity(d)
    if len(dslist)==7:
        for k,obs in outputs.items():csv_write(OUT/(k+'.csv'),obs)
    return outputs
if __name__=='__main__':
    result=aggregate(sys.argv[1:] or DATASETS)
    print({k:len(x) for k,x in result.items()})
