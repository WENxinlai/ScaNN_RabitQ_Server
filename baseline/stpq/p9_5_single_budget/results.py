"""Deterministic summaries. Raw per-trial JSON is immutable."""
from .common import *
from baseline.stpq.p8_system.tables import dist,time_ci
from .seal import check
from statistics import median
def describe(name,v):
    lo,hi=time_ci(v)
    return {name+'_'+k:val for k,val in dict(**dist(v),lo=lo,hi=hi,n=len(v)).items()}
def match(r,h):
    return all(r.get(k)==h.get(k) for k in ['centers','labels','originals','pca','offsets','mapping','s','hashes','bytes'])
def trace(d,j,rec,tag):
    log=rec['log']
    return dict(dataset=d,seed=99+j,path=tag,s=rec['s'],bytes=rec['bytes'],seconds=rec['seconds'],
                calibration=log['seconds'],J=log['decision'].get('J'),proxy=log['decision'].get('proxy'),
                windows=len(log['visits']),pool=[v['n_shapes'] for v in log['visits']],
                projected_h=[v['h'] for v in log['visits']],replay=sum(v['replay'] for v in log['visits']))
def builds():
    trials=[];summary=[];diag=[];laion=[];points=[]
    oldsum={r['dataset']:r for r in table(old.OUT/'BUILD_SUMMARY.csv')}
    for d in CORE:
        for tag in ['P','N','B2']+(['G'] if d=='DBPEDIA' else []):
            for j in range(6):
                rec=locked(f'{d}/{tag}_{j}')
                log=rec.get('log',{})
                visits=log.get('visits',[])
                trials.append(dict(dataset=d,path=tag,j=j,seed=rec['seed'],device=rec['uid'],order=rec['order'],
                    seconds=rec['seconds'],ready=rec['ready'],shape=rec.get('s'),bytes=rec['bytes'],
                    MiB=rec['bytes']/2**20 if rec['bytes'] else None,labels=rec['labels'],
                    nvml_peak_MiB=rec['peak']['nvml_peak_mib'],extra_peak_MiB=rec['peak']['nvml_extra_peak_mib'],
                    calibration_s=log.get('seconds'),exact_s=log.get('times',{}).get('exact'),
                    **{k+'_s':sum(v[k] for v in visits) if visits else None for k in ['project','scan','merge','replay','model']},
                    **{k:v for k,v in rec.get('part',{}).items() if k!='seed'}))
        a={t:[x for x in trials if x['dataset']==d and x['path']==t and x['j']] for t in ('P','N','B2')}
        ratios=[x['seconds']/y['seconds'] for x,y in zip(a['P'],a['N']) if x['ready'] and y['ready']]
        assert all(x['ntrain']==512000 for x in a['P'])
        stats={}
        for tag,rows in a.items():
            stats.update(describe(tag,[x['seconds'] for x in rows]))
            stats[tag+'_peak_MiB']=max(x['nvml_peak_MiB'] for x in rows)
            stats[tag+'_bytes']=rows[0]['bytes']
        for k in ['partition_s','pca_s','calibration_s','encoding_s','exact_s','project_s','scan_s','replay_s','merge_s']:
            stats[k]=median(x[k] for x in a['P'])
        stats['B2_selector_s']=median(x['calibration_s'] for x in a['B2'])
        ref=oldsum[d]
        summary.append(dict(dataset=d,**stats,**describe('P_N',ratios),
            history_P=float(ref['P_median']),history_ratio=float(ref['P_N_median']),
            P_delta_pct=100*(stats['P_median']/float(ref['P_median'])-1)))
        if d=='DBPEDIA':
            for j in range(1,6):
                r=locked(f'{d}/P_{j}');z=locked(f'{d}/G_{j}')
                for tag,x in [('P',r),('G',z)]:
                    k=f'{d}/DG_{j}'
                    if tag=='G' and ready(k):
                        for item in locked(k).get('results',[]):
                            points.append(dict(dataset=d,seed=j+99,shape=x['s'],**item))
                    diag.append(dict(**trace(d,j,x,tag),eta=.90 if tag=='P' else .95,
                        equal_space=True,same_partition=r['labels']==z['labels'] and r['centers']==z['centers'],
                        same_pca=r['pca']==z['pca'],same_index=r['hashes']==z['hashes'],
                        query_check=locked(k)['results'] if tag=='G' and ready(k) and 'results' in locked(k) else None))
    for d in DATASETS[4:]:
        for b in (8,9.75):
            x=locked(f'{d}/H_{b}');v=x['log'];dec=v['decision']
            diagkey=f'{d}/DH_{b}'
            laion.append(dict(dataset=d,B_avg=b,max_h=x['max_h'],s=x['s'],bits=dec.get('bits'),bytes=x['bytes'],
                status='selected' if x['s'] else 'REJECT',reason=v.get('reason'),seconds=v['seconds'],
                evaluated_h=sorted({s[0] for visit in v['history'] for s in visit['keep']}),
                windows=len(v['visits']),max_C=v['visits'][-1]['maxC'],
                **{f"recall_{row['target']}":row['recall'] for row in (locked(diagkey).get('results',[]) if ready(diagkey) else [])}))
    for key,rows in [('BUILD_TRIALS',trials),('BUILD_SUMMARY',summary),('THRESHOLD_DIAGNOSTIC',diag),('LAION_BOUNDARY',laion)]:
        write(key,rows)
    if points:write('THRESHOLD_POINTS',points)
    return summary,diag,laion

def transfer():
    eq=[];cases=[];ann=[];quant=[]
    historical=table(old.OUT/'REQUESTS_75.csv')
    for d in CORE:
        for j in range(1,6):
            a=locked(f'{d}/EQ_{j}');r=locked(f'{d}/P_{j}');h=hist(d,j)
            q=locked(f'{d}/QUERY_{j}')
            s=a['new']['decision']['s']
            flags=dict(a['same'],split=s==a['previous']['s']==h['s'],
                       old_new_ids=all(z['old_rebuilt']==z.get('new_snapshot') for z in q['ids']),
                       archived_hits=all(z['archive_hits'] for z in q['ids']),
                       fresh_ids=all(z['old_rebuilt']==z.get('fresh') for z in q['ids']),
                       fresh_index=match(r,h))
            equiv=all(flags.values())
            eq.append(dict(dataset=d,seed=j+99,previous=h['s'],new=s,fresh=r['s'],bits=a['new']['decision'].get('bits'),
                resident_bytes=h['bytes'],**flags,pass_all=equiv,raw_split_flag=a['same']['split'],
                ids_sha=a['old_ids'],gt_sha=a['old_gt'],trace_sha=a['old_history_sha'],index_sha=hashobj(a['fields'])))
            for row in q['results'] if 'results' in q else []:
                ref=next(t for t in historical if t['dataset']==d and int(t['seed'])==99+j and float(t['target'])==row['target'])
                ann.append(dict(dataset=d,seed=99+j,**row,old_qps=float(ref['P_qps']),old_recall=float(ref['P_recall']),
                    qps_delta_pct=100*(row['qps']/float(ref['P_qps'])-1)))
            for t in historical:
                if t['dataset']!=d or int(t['seed'])!=j+99:continue
                cases.append(dict(dataset=d,seed=99+j,target=t['target'],scope=t['scope'],eligible=equiv,
                    historical_recall=t['P_recall'],historical_ref_ratio=t['ref_ratio'],
                    historical_absolute=t['absolute'],historical_joint=t['joint']))
            if j!=1:continue
            z=q['quant']
            source=next(t for t in table(P9/'MAIN.csv') if t['dataset']==d and t['method']=='SMQ')
            prior=read(P9/d/'SMQ.json')
            rec=prior if z['reuse'] else z['fresh']
            b2=[locked(f'{d}/B2_{k}') for k in range(1,6)]
            assert all(t['hashes']==r['hashes'] for t in b2)
            quant.append(dict(dataset=d,source='P9' if z['reuse'] else 'P9.5',s=r['s'],bytes=r['bytes'],
                **{k:v['rmse'] for k,v in rec['errors'].items()},residual_nmse=rec['nmse'],original_nmse=rec['original'],
                retention=[v['retained'] for v in rec['retention']],top100_check=z['top100_check'],difference=z['abs_diff'],
                B1_P9_s=source['B1'] if z['reuse'] else None,B2_P9_s=source['B2'],
                **describe('B2',[t['seconds'] for t in b2]),calibration_s=median(t['log']['seconds'] for t in b2)))
    for key,rows in [('EQUIVALENCE',eq),('HISTORY_30',cases),('QUERY_REGRESSION',ann),('QUANT_REGRESSION',quant)]:
        write(key,rows)
    return eq,cases,ann,quant

def detection():
    rows=[];report=[]
    oldrow={x['window']:x for x in table(FE/'DEDUP.csv') if x['dataset']=='COHERE_FIXED'}
    for j in range(6):
        for x in locked(f'DEDUP_{j}')['rows']:
            for window in ('cold','hot'):
                v=x.get(window,{})
                rows.append(dict(j=j,window=window,method=x['method'],seconds=x.get(window+'_s'),
                    index_bytes=x['index_bytes'],verify_bytes=x['gpu_verify_bytes'],
                    upload_bytes=x[window+'_upload_bytes'],nvml_peak_MiB=x.get('peak' if window=='cold' else 'hot_peak',{}).get('nvml_peak_mib'),
                    host_peak_kib=x['host_peak_kib'],passed=(v.get('precision') or 0)>=.999 and (v.get('recall') or 0)>=.95,**v))
    for window in ('cold','hot'):
        rr=[x for x in rows if x['j'] and x['window']==window]
        stats={};dur={}
        for m in 'PN':
            group=[x for x in rr if x['method']==m]
            dur[m]=np.array([x['seconds'] for x in group])
            stats.update(describe(m,dur[m]))
            for k in ('tp','fp','fn','precision','recall'):
                values=[x[k] for x in group]
                stats[m+'_'+k+'_min']=min(values);stats[m+'_'+k+'_max']=max(values)
        passed=len(rr)==10 and all(x['passed'] for x in rr)
        if passed:stats.update(describe('speedup',dur['N']/dur['P']))
        ref=float(oldrow[window]['P_median'])
        report.append(dict(window=window,all_pass=passed,history_P=ref,P_delta_pct=100*(stats['P_median']/ref-1),**stats))
    write('DEDUP_TRIALS',rows);write('DEDUP_REGRESSION',report)
    return report

if __name__=='__main__':
    check();builds();transfer();detection()
