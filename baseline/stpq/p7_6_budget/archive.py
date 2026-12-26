"""Post-lock audit. Never supplies measurements to budget selection."""
from .common import *
from baseline.stpq.p7_5_auto_split.rules import score,choose,space

def v3():
    lock75('SELECTOR_LOCK')
    prior=table(prev.OUT/'ABLATION_EXTENDED.csv')
    out=[];hist=[]
    for d in DATASETS:
        inp=lock75(d+'/INPUT');hw=lock75('PARAMETERS')
        cal=read(prev.OUT/d/'CALIBRATION.json')
        for pct in (100,120):
            a=next(x for x in cal if not x['trial'] and x['method']=='B' and x['budget']==pct)
            last=a['history'][-1]
            rows=last['replay']
            for x in rows:x['s']=tuple(x['s'])
            observed=set((x['s'],x['C'],x['R']) for x in rows)
            want={(tuple(s),c,r) for s in last['selection'] for c in TCS if c<=a['visits'][-1]['maxC'] for r in inp['R'] if c*inp['L']>=r}
            grid=space(np.load(inp['pca'])['eigenvalues'].astype(float),inp,pct,hw)
            complete=bool(want) and want==observed
            if complete:
                values=score(inp,hw,rows,'F')
                assert list(choose(grid,inp,values)['s'] or [])==(a['decision']['s'] or [])
            for eps in EPS[1:]:
                r=next(x for x in prior if x['dataset']==d and int(x['budget'])==pct and x['case']==f'B_tolerance_{eps}')
                best=choose(grid,inp,values,eps) if complete else {}
                out.append(dict(dataset=d,budget=pct,eps=eps,scope='complete final replay shortlist' if complete else 'MISSING live decision table',
                    archived_s=a['decision']['s'],s=best.get('s'),bytes=best.get('bytes'),observed=len(observed),expected=len(want),
                    proxy_only=r['s'],proxy_case=r['case'],proxy_status=r['status']))
        for x in table(prev.OUT/'SAME_DENOMINATOR.csv'):
            if x['dataset']==d and x['method']=='B':
                hist.append(dict(dataset=d,target=x['target'],small=x['small'],large=x['large'],extra_mib=x['saved_mib'],
                    qps_change_pct=100*(1/float(x['ratio'])-1) if x['ratio'] else None))
    csv_write(OUT/'V3.csv',out);csv_write(OUT/'P75_TRADEOFF.csv',hist)

def cal():
    raw=[];diag=[];tiers=[]
    for d in DATASETS:
        for j in range(3):
            path=OUT/d/f'CAL_{j}.json'
            if not path.exists():continue
            for z in read(path):
                if not z['trial']:continue
                allvis=[w for t in z['tiers'] for w in t['visits']]
                samples=[t['times'] for t in z['tiers'] if 'times' in t] or [z['times']]
                def tot(key):return sum(w.get(key,0.) for w in allvis)
                def tm(key):return sum(w.get(key,0.) for w in samples)
                row=dict(dataset=d,step=j,method=z['method'],trial=z['trial'],s=z['decision']['s'],tier=z['tier'],
                    seconds=z['seconds'],peak_mib=z['peak']/2**20,gt=tm('exact'),project_scan=tot('project_scan'),
                    project=tot('project') if j==2 else None,scan=tot('scan') if j==2 else None,
                    replay=tot('replay'),merge=tot('merge'),model=tot('model'),route=tot('route'),projection_rows=tot('projected_rows'),
                    encoded=tot('encoded'),payload_scans=tot('pairs'))
                row['residual_s']=row['seconds']-sum(row[k] for k in ('gt','project_scan','replay','merge','model','route'))
                raw.append(row)
                for num,t in enumerate(z['tiers'],1):
                    tiers.append(dict(dataset=d,step=j,method=z['method'],trial=z['trial'],tier=num,cap=t['cap'],s=t['decision']['s'],
                        seconds=t['seconds'],max_h=max(w['h'] for w in t['visits']),max_C=max(w['maxC'] for w in t['visits']),
                        computed_pairs=sum(w['pairs'] for w in t['visits']),encoded=sum(w['encoded'] for w in t['visits']),
                        cached_windows=sum(w.get('cached',False) for w in t['visits']),cached_replays=sum(w.get('reused',0) for w in t['visits'])))
            v=read(OUT/d/f'CHECK_{j}.json')
            for k,t in enumerate(v['tiers'],1):
                x=next((x['no_replay']['s'] for x in t['history'] if x['no_replay']['s']),None)
                diag.append(dict(dataset=d,step=j,tier=k,observed=t['decision']['s'],without_replay_observed_path=x,
                    all_no_replay_visits_available=bool(x or t['decision']['s'] is None),replayed=sum(v['n_replayed'] for v in t['visits'])))
    groups=[]
    for key in sorted(set((x['dataset'],x['step'],x['method']) for x in raw)):
        r=[x for x in raw if (x['dataset'],x['step'],x['method'])==key]
        assert len(r)==5
        groups.append(dict(dataset=key[0],step=key[1],method=key[2],s=r[0]['s'],
            **{k:np.median([x[k] for x in r]) for k in list(r[0])[6:] if r[0][k] is not None},
            **stats([x['seconds'] for x in r])))
    for name,rows in [('CALIBRATION_TRIALS',raw),('CALIBRATION_SUMMARY',groups),('TIER_COSTS',tiers),('REPLAY_DIAGNOSTIC',diag)]:
        csv_write(OUT/(name+'.csv'),rows)
if __name__=='__main__':v3();cal()
