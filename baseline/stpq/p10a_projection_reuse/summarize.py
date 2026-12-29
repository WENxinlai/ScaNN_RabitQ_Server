"""P10-A archival audit and paired statistics. No CUDA calls."""
from .common import *
from .gate import ids_ok
from collections import defaultdict
import math
order=['DEEP256','DBPEDIA','COHERE','GIST']
def stats(a,stem=''):
    a=np.asarray(a)
    q1,m,q3=np.percentile(a,[25,50,75])
    lo,hi=np.percentile(np.median(a[resample(len(a))],axis=1),[2.5,97.5])
    return {stem+k:v for k,v in dict(median=m,q25=q1,q75=q3,iqr=q3-q1,lo=lo,hi=hi,n=len(a)).items()}
def resample(n):
    return np.random.default_rng(100).integers(0,n,(2000,n))
def verify():
    ids_ok()
    corr=[];pts=[];controls=[];events=[];reuse=[]
    qr={r['dataset']:r for r in table(ref.OUT/'QUANT_REGRESSION.csv')}
    for d in order:
        for j in range(1,6):
            key=d+f'/verify_{j}'
            z=locked(key);c=z['checks']
            p=ref.locked(d+f'/P_{j}')
            assert z['sha']==p['state_hash'] and c['A2']['hashes']==p['hashes']
            v=locked(d+f'/IDS_{j}')
            assert p['s']==v['s']==c['full']['decision']['s']==c['hybrid']['decision']['s']
            row=dict(dataset=d,seed=99+j,s=p['s'],state=z['sha'],bytes=p['bytes'],index_sha=hashobj(p['hashes']),
                fields=v['fields'],n_fields=len(p['hashes']),id_points=len(v['points']),
                raw_diffs=c['A2']['raw_diffs'],**c['full']['checks'])
            row['hybrid']=c['hybrid']['valid']
            row['valid']=all(x['valid'] for x in c.values()) and all(t['same'] for t in v['points'])
            assert row['valid']
            corr.append(row)
            pts.extend(dict(dataset=d,seed=99+j,**t) for t in v['points'])
            if j==1:
                orig=read(ref.P9/'LOCK.json')['inputs'][d]
                assert orig['hashes']==p['hashes'] and qr[d]['source']=='P9'
                reuse.append(dict(index_sha=row['index_sha'],source_file=str(ref.P9.relative_to(ROOT)/d/'SMQ.json'),
                    sha256=sha(ref.P9/d/'SMQ.json'),**{k:v for k,v in qr[d].items() if k in
                    'dataset s bytes random near10 near100 residual_nmse original_nmse retention top100_check difference'.split()}))
        z=locked(d+'/controls')
        controls.extend(dict(dataset=d,rows_covered=z['covered'],stride=z['strided'],clone_stride=z['cloned'],**t) for t in z['rows'])
        for m in ['instrument','full']:
            z=locked(d+'/events_'+m)
            assert len(z['events'])==len(z['visits'])
            for v,e in zip(z['visits'],z['events']):
                events.append(dict(dataset=d,method=m,h=v['h'],rows=v['projected_rows'],total_event_ms=sum(e.values()),
                             wall_ms=1000*v['project'],**{k+'_ms':val for k,val in e.items()}))
    for n,v in zip(['CORRECTNESS','ID_POINTS','NUMERICS','PROJECTION_EVENTS','QUANT_REUSE'],[corr,pts,controls,events,reuse]):write(n,v)
    return len(corr),len(pts)

def measures(t):
    p=t['part'];log=t['log'];vs=log['visits'];work=log.get('work',[])
    stages={k:sum(v[k] for v in vs) for k in ['route','project','scan','merge','model','replay']}
    stages.update({k:log['times'][k] for k in ['sample','exact']})
    stages['other']=p['select_s']-sum(stages.values())
    base_calls=sum(math.ceil(v['projected_rows']/32768) for v in vs)
    rows=sum(v['projected_rows'] for v in vs)
    base_cols=sum(v['projected_rows']*v['h'] for v in vs)
    calls=sum(w['calls'] for w in work) if work else base_calls
    cols=sum(w['row_cols'] for w in work) if work else base_cols
    return dict(visits=len(vs),widths=[v['h'] for v in vs],visited=rows,base_gemms=calls,
              projected_rows=sum(w['rows'] for w in work if w['calls']) if work else rows,
              center_gemms=len(vs),residual_hits=sum(w['hit'] for w in work),row_columns=cols,
              avoided_flops=2*sum(t['s'])*(base_cols-cols),flops=2*sum(t['s'])*cols,
              **{k+'_ms':1000*x for k,x in stages.items()},
              **{k[:-2]+'_ms':1000*p[k] for k in ('partition_s','layout_s','pca_s','select_s','encoding_s') if k in p})

def builds():
    raw=[];g=defaultdict(list);st=[];mem=[];contrast=[]
    for d in order:
        for win,ms in [('B1','A0 A2 N'),('B2','A0 A1 A1B A2 A4 N'),('B3','A0 A4 N')]:
            for j in range(7):
                for k,m in enumerate(ms.split()[::1 if j%2 else -1]):
                    key=f'{d}/{win}_{j}_{m}';t=locked(key)
                    assert (t['method'],t['order'],t['uid'])==(m,k,locked(d+'/GPU')['uid'])
                    row={x:t.get(x) for x in 'dataset window method j seed order uid seconds valid bytes s oom'.split()}
                    row['file']=key+'.json'
                    if t.get('peak'):
                        row.update({k:v for k,v in t['peak'].items() if k!='coverage'})
                    if 'log' in t:row.update(measures(t))
                    raw.append(row)
                    if j and t['valid']:g[d,win,m].append(row)
    write('RAW_TRIALS',raw)
    ab=[]
    for (d,win,m),t in g.items():
        key=dict(dataset=d,window=win,method=m)
        obs=lambda name:np.array([r[name] for r in t])
        x=obs('seconds')*1000
        pk=obs('nvml_peak_mib');extra=obs('nvml_extra_peak_mib')
        rec=dict(**key,**stats(x,'ms_'),max_peak_MiB=pk.max(),bytes_min=obs('bytes').min(),bytes_max=obs('bytes').max())
        mem.append(dict(**key,n=len(t),index_MiB=rec['bytes_max']/2**20,peak_max=pk.max(),
               peak_median=np.median(pk),extra_max=extra.max(),torch_peak_max=max(obs('torch_peak_mib')),
               min_samples=obs('samples').min(),min_index_bytes=rec['bytes_min'],max_index_bytes=rec['bytes_max']))
        for ctrl in ['A0','N']+(['A1'] if win=='B2' and m in ('A1B','A4') else []):
            refby={r['j']:r for r in g[d,win,ctrl]}
            pairs=[(r,refby[r['j']]) for r in t if r['j'] in refby]
            if not pairs:continue
            u,v=np.array([[r['seconds']*1000,b['seconds']*1000] for r,b in pairs]).T
            rec.update(stats(u/v,'vs_'+ctrl+'_'),**stats(v-u,'saved_'+ctrl+'_ms_'))
            if 'select_ms' in t[0] and ctrl=='A0':
                for name in ['select_ms','project_ms','encoding_ms']:
                    contrast.append(dict(**key,stage=name,**stats([b[name]-r[name] for r,b in pairs],'saved_')))
        ab.append(rec)
        if 'select_ms' in t[0]:
            metrics=[k for k in measures(locked(t[0]['file'][:-5])) if k!='widths']
            st.append(dict(**key,n=len(t),**{k:np.median(obs(k)) for k in metrics}))
    write('MEMORY',mem);write('STAGE_BREAKDOWN',st);write('STAGE_PAIRS',contrast);write('ABLATION',ab)
    for win,name in zip(['B1','B2','B3'],['ENCODING','QUANT_PREPARATION','BUILD_SUMMARY']):
        write(name,[r for r in ab if r['window']==win])
    return dict(warmups=sum(not t['j'] for t in raw),formal=sum(t['j']>0 for t in raw),
                failures=[r['file'] for r in raw if not r['valid']],max_peak=max(r.get('nvml_peak_mib',0) for r in raw))

def query():
    out=[];times=[]
    for d in order:
        z=locked(d+'/ANN')
        raw={(r['C'],r['R']):r for r in z['raw']}
        for (c,r),t in raw.items():
            assert np.shape(t['raw'])==(12,3)
            assert np.isclose(t['qps'],t['batch']/np.median(np.mean(t['raw'],axis=1)))
            for j,obs in enumerate(t['raw']):
                times.append(dict(dataset=d,method='A4' if r else 'N',C=c,R=r,round=j//2+1,
                    direction='reverse' if j%2 else 'forward',batch=t['batch'],t1=obs[0],t2=obs[1],t3=obs[2]))
        for o in z['old']:
            p=raw[o['C'],o['R']];n=raw[o['N_C'],0]
            ok=p['recall']>=o['target'] and n['recall']>=o['target']
            key=next(k for k in locked(d+'/IDS_1')['points'] if k['target']==o['target'])
            assert p['id_hash']==key['sha']
            row=dict(dataset=d,target=o['target'],batch=p['batch'],C=p['C'],R=p['R'],L=p['L'],N_C=n['C'],
                recall=p['recall'],N_recall=n['recall'],both_pass=ok,qps=p['qps'],N_qps=n['qps'],
                archive_qps=o['qps'],historical_change_pct=100*(p['qps']/o['qps']-1),id_match=True,
                N_repeat_hits=n['repeat_hits'],rounds=6)
            draw=resample(6)
            def sample(t,k):
                a=np.mean(t['raw'],axis=1).reshape(6,2)
                row.update({k+name:val for name,val in zip(['ms_q25','ms_median','ms_q75'],np.percentile(a*1000,[25,50,75]))})
                return np.median(a[draw],axis=(1,2))
            x=sample(p,'P_');y=sample(n,'N_')
            if ok:
                lo,hi=np.percentile(y/x,[2.5,97.5])
                row.update(speedup=p['qps']/n['qps'],lo=lo,hi=hi)
            out.append(row)
    write('QUERY_REGRESSION',out);write('QUERY_TRIALS',times)
    return len(out),sum(r['both_pass'] for r in out)

def dedup():
    info=locked('DEDUP_DONE')
    trials=[];rows=[]
    for j in range(7):
        for k,r in enumerate(locked(f'DEDUP_{j}')['rows']):
            assert r['ready']
            for win in ('cold','hot'):
                t=r[win];pk=r['peak' if win=='cold' else 'hot_peak']
                trials.append(dict(window=win,j=j,order=k,method=r['method'],C=r['C'],R=r['R'],seconds=r[win+'_s'],
                    peak_mib=pk['nvml_peak_mib'],verify_bytes=r['gpu_verify_bytes'],upload_bytes=r[win+'_upload_bytes'],
                    passes=(t['precision'] or 0)>=.999 and t['recall']>=.95,disagreements=r['cold_hot_disagreements'],**t))
    write('DEDUP_TRIALS',trials)
    for win in ('cold','hot'):
        row=dict(window=win,positive=info['positive'],gt_sha=info['gt'])
        obs={}
        for m in 'PN':
            t=[r for r in trials if r['window']==win and r['method']==m and r['j']]
            assert len(t)==6
            obs[m]=np.array([r['seconds']*1000 for r in t])
            row.update(stats(obs[m],m+'_ms_'))
            row[m+'_passed']=sum(x['passes'] for x in t)
            for metric in ['tp','fp','fn','precision','recall','peak_mib','verify_bytes']:
                vals=[x[metric] for x in t]
                row[m+'_'+metric+'_min']=min(vals)
                row[m+'_'+metric+'_max']=max(vals)
        if row['P_passed']==row['N_passed']==6:
            row.update(stats(obs['N']/obs['P'],'speedup_'),**stats(obs['N']-obs['P'],'saved_ms_'))
        rows.append(row)
    write('DEDUP_REGRESSION',rows)
    return dict(formal=24,quality_passed=sum(t['passes'] for t in trials if t['j']))

def main():
    init()
    assert sha(OUT/'DEVELOPMENT.csv')==locked('PLAN')['development']
    for p in [ref.OUT,ref.P9]:
        subprocess.run(['sha256sum','--quiet','-c','SHA256SUMS'],cwd=p,check=True)
    for p in OUT.rglob('*.sha256'):locked(str(p.relative_to(OUT).with_suffix('')))
    from .checks import extra
    audit=dict(extra=extra(),correctness=verify(),timing=builds(),ann=query(),dedup=dedup(),
               prior_manifests={str(p.relative_to(ROOT)):sha(p/'SHA256SUMS') for p in (ref.OUT,ref.P9)},
               uid={d:locked(d+'/GPU')['uid'] for d in order},
               freeze=sha(path('FROZEN')),protocol=sha(OUT/'PROTOCOL.md'),lock=sha(path('LOCK')),
               bootstrap=dict(reps=2000,seed=100,unit='paired round',interval='percentile 95%'),
               scope='Timing and numerical checks on the specified SM70 stack and four datasets only',
               excluded_dbpedia_inexact=['maximum','increment','adaptive'],A3='diagnostic only')
    audit['formal_complete']=audit['timing']['formal']==288 and audit['ann'][0]==6 and audit['dedup']['formal']==24
    audit['equivalent']=audit['correctness']==(20,30) and not audit['timing']['failures']
    audit['B2_faster_than_N']=[r['dataset'] for r in table(OUT/'QUANT_PREPARATION.csv')
                                 if r['method']=='A4' and float(r['vs_N_median'])<1]
    corr=table(OUT/'CORRECTNESS.csv')
    ids=table(OUT/'ID_POINTS.csv')
    audit['strict_counts']=dict(decisions=sum(r['decision']=='True' for r in corr),
        indices=sum(r['fields']=='True' for r in corr),
        unchanged_resident=sum(int(r['bytes'])==ref.locked(r['dataset']+'/P_'+str(int(r['seed'])-99))['bytes'] for r in corr),
        ids=sum(r['same']=='True' for r in ids),historical_points=len(ids),
        min_fields_per_index=min(int(r['n_fields']) for r in corr),p9_seed100=len(table(OUT/'QUANT_REUSE.csv')))
    audit['a4_ratio_ci_upper_below_one']={win:[r['dataset'] for r in table(OUT/'ABLATION.csv')
        if r['method']=='A4' and r['window']==win and float(r['vs_N_hi'])<1] for win in ('B2','B3')}
    audit['ann_ci_lower_above_one']=sum(float(r.get('lo') or 0)>1 for r in table(OUT/'QUERY_REGRESSION.csv'))
    print(audit)
    dump(OUT/'AUDIT.json',audit)
if __name__=='__main__':main()
