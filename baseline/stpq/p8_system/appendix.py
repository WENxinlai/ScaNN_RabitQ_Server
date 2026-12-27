"""Auxiliary and cross-set experiments. Historical results are unpaired."""
from .tables import *

def auxiliary():
    allrows=[];summary=[]
    for d in DATASETS:
        aux=locked(d+'/AUX')
        for method in ('flat','pq','cagra'):
            rows=[r for r in aux['rows'] if r['method']==method]
            assert len(rows)==dict(flat=13,pq=26,cagra=90)[method]
            valid=[r for r in rows if 'error' not in r]
            lineage=aux.get('source','P8/cuvs_env')
            for r in rows:
                allrows.append(dict(**r,lineage=lineage))
            for goal in TARGETS[d]:
                passing=[r for r in valid if float(r['recall'])>=goal]
                win=max(passing,key=lambda z:float(z['qps']),default={})
                summary.append(dict(dataset=d,method=method,lineage=lineage,n=len(rows),failed=len(rows)-len(valid),
                 target=goal,maximum=max((float(r['recall']) for r in valid),default=None),
                 recall=win.get('recall'),qps=win.get('qps'),parameters=win.get('parameters')))
    write('AUX_GRID',allrows);write('AUX_TARGETS',summary)
    f=ROOT/'V100/e2e_dedup_v3/POINTS.csv'
    raw=list(csv.DictReader(f.open()))
    groups={}
    for r in raw:
        if r['dataset'] in ('COHERE','LAION') and r['method'] in ('nemo','semhash'):
            key=tuple(r[k] for k in ('dataset','method','batch','tau'))
            groups.setdefault(key,[]).append(r)
    hist=[]
    for (d,m,n,t),rows in groups.items():
        for target in [.95,.99]:
            ok=[r for r in rows if float(r['precision'] or 0)>=.999 and float(r['duplicate_recall'] or 0)>=target]
            z=min(ok,key=lambda r:float(r['median_s']),default={})
            hist.append(dict(source=str(f),sha=sha(f),dataset=d,method=m,batch=n,tau=t,target=target,
              measured=len(rows),eligible=len(ok),configuration=z.get('configuration'),hot_s=z.get('median_s'),
              recall=z.get('duplicate_recall'),precision=z.get('precision'),paired=False))
    write('DEDUP_HISTORICAL',hist)
    return allrows

def dedup():
    grid=[];timing=[];results=[];traffic=[]
    for d in ['COHERE','LAION_S100']:
        raw=locked(d+'/DEDUP')
        plan=locked(d+'/DEDUP_PLAN')
        info=raw['stamp'];key=info['dataset']
        assert info==plan['stamp'] and info['cross_id_intersection']==0
        for r in plan['grid']:grid.append(dict(dataset=key,selection=info['calibration'],**r))
        for z in raw['rows']:
            flat={k:v for k,v in z.items() if k not in ('peak','hot_metrics','stream_metrics')}
            timing.append(dict(dataset=key,**flat,**z['peak'],**{'hot_'+k:v for k,v in z.get('hot_metrics',{}).items()},
                   **{'stream_'+k:v for k,v in z.get('stream_metrics',{}).items()}))
            if not z['trial'] or not z['ready']:continue
            traffic.append(dict(dataset=key,trial=z['trial'],method=z['method'],C=z['C'],R=z['R'],tau=z['tau'],batch=z['batch'],
                raw_S_host=info['base_host_bytes'],fp32_S_device=info['fp32_verification_gpu_bytes'],
                extra_FP32_host_copy=0,index=z['index_bytes'],static_device=z['total_index_and_vectors'],
                cold_h2d=z['cold_in_bytes'],hot_h2d=z['host_query_bytes'],hot_d2h=z['hot_out_bytes'],
                after_upload_witness_h2d=0,stream_d2h=z.get('stream_output_bytes'),
                cold_peak_mib=z['peak']['nvml_peak_mib']))
        for req in plan['requests']:
            n,t,goal=(req[k] for k in ('batch','tau','target'))
            for window in (['cold','hot']+(['stream'] if n==10000 else [])):
                line=dict(dataset=key,selection=info['calibration'],batch=n,tau=t,target=goal,window=window)
                observed={}
                for method,pt in req['points'].items():
                    pre=method+'_'
                    if not pt:
                        line[pre+'status']='NO_OPERATING_POINT'
                        continue
                    z=[r for r in raw['rows'] if r['trial'] and r['method']==method and
                           all(r[k]==pt[k] for k in ('batch','tau','C','R'))]
                    assert [r['trial'] for r in z]==list(range(1,6))
                    line.update({pre+'C':pt['C'],pre+'R':pt['R']})
                    if not all(r['ready'] for r in z):
                        line[pre+'status']='REJECT'
                        continue
                    scores=[r if window=='cold' else r[window+'_metrics'] for r in z]
                    times=np.array([r[window if window!='stream' else 'stream_s'] for r in z])
                    passed=sum((r['precision'] or 0)>=.999 and (r['recall'] or 0)>=goal for r in scores)
                    status='PASS' if passed==5 else ('NO_POSITIVES' if not scores[0]['positive'] else 'QUALITY_FAIL')
                    line.update({pre+'status':status,pre+'passed':passed,pre+'positive':scores[0]['positive'],
                        pre+'index_MiB':median(r['index_bytes'] for r in z)/2**20})
                    for metric in ('recall','precision','tp','fp','fn','tn'):
                        values=[r[metric] for r in scores if r[metric] is not None]
                        for fun in (min,max):line[pre+metric+'_'+fun.__name__]=fun(values,default=None)
                    for k,v in dist(times).items():line[pre+k]=v
                    if passed==5:observed[method]=times
                line['comparable']=len(observed)==2
                if line['comparable']:
                    ratios=observed['N']/observed['F']
                    line['ratio']=median(ratios)
                    line['lo'],line['hi']=time_ci(ratios)
                    line['stable_saving']=line['lo']>1
                    line['saving_s']=median(observed['N']-observed['F'])
                results.append(line)
    for name,r in [('DEDUP_GRID',grid),('DEDUP_TIMINGS',timing),('DEDUP_MEMORY',traffic),('DEDUP_TARGETS',results)]:write(name,r)
    return results
