from .common import *
from collections import defaultdict
def corr(rows,x,y):
    a,b=[np.array([r[k] for r in rows],float) for k in (x,y)]
    if min(a.std(),b.std())<1e-13:return None
    return float(np.corrcoef(a,b)[0,1])
def describe(z):
    spectra=z['SPECTRUM'];out=[]
    for ds in DATASETS+['POOLED']:
        subset=[x for x in spectra if ds in ('POOLED',x['dataset'])]
        byh=defaultdict(list)
        for row in subset:byh[row['dataset'],row['h']].append(row)
        widths=[dict(E1=a[0]['E1'],E2=a[0]['E2'],h=a[0]['h'],post_route=np.mean([x['post_route'] for x in a])) for a in byh.values()]
        out.append(dict(dataset=ds,indices=len(subset),widths=len(widths),e1_survival=corr(widths,'E1','post_route'),e2_survival=corr(widths,'E2','post_route'),e_rmse=corr(subset,'E','rmse'),e_loss=corr(subset,'E','rerank_loss')))
    csv_write(OUT/'CORRELATION.csv',out)
    diagnostic=[]
    for d in DATASETS:
        for budget in (100,120):
            sel=locked('SELECTOR_LOCK')['choices'][d][str(budget)]
            group=[x for x in z['TARGETS'] if x['dataset']==d and x['budget']==budget]
            same=[x for x in z['MODEL_CHECK'] if x['dataset']==d and x['budget']==budget]
            for g in TARGETS[d]:
                y={x['method']:x for x in group if x['target']==g};a=y['direct'];b=y['sweep']
                pred=next((x for x in sel['points'] if x['target']==g),{})
                best=None;hats=None
                if pred:
                    admitted=[x for x in same if x['s']==tuple(sel['s']) and x['formal']>=g]
                    if admitted:
                        best=min(admitted,key=lambda x:x['actual_s'])
                        hats=min(admitted,key=lambda x:x['est_s'])
                if not pred:issue='false rejection' if y['reference'].get('s') else 'reject / no common reference'
                elif not b.get('s'):issue='split cannot reach target'
                elif a['recall']<g:issue='query parameter underprediction'
                elif a['status']=='SPEED_FAIL' and b['status']=='PASS':issue='query parameter throughput'
                elif b['status']=='SPEED_FAIL':issue='fixed split throughput'
                else:issue=a['status']
                diagnostic.append(dict(dataset=d,budget=budget,target=g,issue=issue,replay=pred.get('F'),prediction=pred.get('pred'),direct=a.get('recall'),direct_ret=a.get('ret_ratio'),sweep_ret=b.get('ret_ratio'),p5_ret=y['p5'].get('ret_ratio'),C=pred.get('C'),R=pred.get('R'),sweep_C=b.get('C'),sweep_R=b.get('R'),
                    model_on_actual_feasible_C=hats['C'] if hats else None,model_on_actual_feasible_R=hats['R'] if hats else None,
                    cost_only_retention=best['actual_s']/hats['actual_s'] if best else None,
                    cost_only_n=len(admitted) if pred else None))
    csv_write(OUT/'FAILURE_ATTRIBUTION.csv',diagnostic)
    sensitivity=[]
    for case in ['64','128','256','512','seed42','seed2026','pca','200','400']:
        zz=[x for x in z['SENSITIVITY'] if x['case']==case]
        def med(k):
            a=[r[k] for r in zz if r.get(k)!=None]
            return np.median(a) if a else None
        sensitivity.append(dict(case=case,requests=len(zz),seconds=med('seconds'),saved=med('saved'),flips=sum(r['changed'] for r in zz),reject=sum(r['rejected'] for r in zz),heldout_fail=sum(r['heldout_fail'] for r in zz),heldout_checked=sum(r['heldout_checked'] for r in zz),heldout_pass=sum(r['heldout_all_pass'] for r in zz),removed=med('removed'),sub_pp=med('sub_bias_pp'),global_pp=med('global_bias_pp')))
    csv_write(OUT/'SAMPLING_SUMMARY.csv',sensitivity)
    rows=[];totals=[]
    for pct in (100,120):
        for name in ['direct','sweep','p5']:
            sub=[x for x in z['TARGETS'] if x['budget']==pct and x['method']==name]
            groups=[]
            for d in DATASETS:
                own=[x for x in sub if x['dataset']==d]
                ok=lambda f:all(f(x) for x in own)
                row=dict(dataset=d,budget=pct,method=name,reached=ok(lambda x:x.get('recall',0)>=x['target']),pass90=ok(lambda x:x['status']=='PASS'),pass95=ok(lambda x:x.get('ret_ratio',0)>=.95),n=len(own),measured=sum('s' in x for x in own),minimum=min((x['ret_ratio'] for x in own),default=None) if ok(lambda x:'ret_ratio' in x) else None)
                rows.append(row);groups.append(row)
            def score(k):return sum(x[k] for x in groups[:4])+int(all(x[k] for x in groups[4:]))
            totals.append(dict(budget=pct,method=name,covered=sum('s' in x for x in sub),abs_hits=sum(x.get('recall',0)>=x['target'] for x in sub),pass90=sum(x['status']=='PASS' for x in sub),pass95=sum(x.get('ret_ratio',0)>=.95 for x in sub),datasets_reached=score('reached'),datasets_90=score('pass90'),datasets_95=score('pass95')))
    csv_write(OUT/'SCORECARD.csv',rows);csv_write(OUT/'TOTALS.csv',totals)
    return totals,out,diagnostic,sensitivity
def paired_cal():
    out=[]
    for ds in DATASETS:
        a=read(OUT/ds/'CAL_PAIR.json')
        for pct in (100,120):
            for m in ['p5','joint']:
                q=[r for r in a if r['budget']==pct and r['method']==m and r['trial']]
                assert len(q)==5
                row=dict(dataset=ds,budget=pct,method=m,**stats([r['seconds'] for r in q]))
                for f in ['exact','probe_exact_gt_s','prefix_projection_bias_s','shared_prefix_scan_s','project_scan','merge','model','replay']:
                    row[f]=np.median([x['stage'].get(f,sum(k.get(f,0) for k in x.get('visits',[]))) for x in q])
                out.append(row)
    csv_write(OUT/'CALIBRATION_PAIRED.csv',out)
    return out
