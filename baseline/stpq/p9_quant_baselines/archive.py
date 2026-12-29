from common import *
import csv, statistics, platform
def write(k,rows):
    if not rows:return
    with (out/(k+'.csv')).open('w') as fp:
        w=csv.DictWriter(fp,list(dict.fromkeys(c for row in rows for c in row)),lineterminator='\n')
        w.writeheader();w.writerows(rows)
def signature(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def extra(d,m,a,z):
    inv=a['inventory'];n=z['meta']['nonzero_n'];D=z['meta']['d']
    if m=='SMQ':
        b=payload=sum(k*j for k,j in zip(z['s'],[16,8,4]))/D
        code=['head','mid','far','beta_head','beta_aux','scale_mid','scale_far']
    elif m=='RaBitQ':
        b=payload=8
        code=['short_codes','long_codes','short_factors','extra_factors']
    elif m=='FP16':b=payload=16;code=['vectors']
    elif m.startswith('SAQ'):
        b=a['nominal'];payload=sum(k*j for k,j in a['segments'])/D
        code=['short','long','extra','alignment']
    else:
        b=payload=a['nominal']/D;code=['code','packed','dist_x0','factors']
    resident=sum(inv.values());aux=inv.get('fp32_rerank',0)
    return dict(requested_bpd=b,payload_bpd=payload,effective_bpd=sum(inv[j] for j in code)*8/n/D,
        resident_bytes=resident,MiB=resident/2**20,rerank_bytes=aux,
        bytes_without_rerank=resident-aux,vs_smq_bytes=resident-z['bytes'],
        structure=str(a.get('segments') or (z['s'] if m=='SMQ' else '')),rows=n,D=D)
def collect():
    lock=load('LOCK.json')
    assert signature(out/'LOCK.json')==(out/'LOCK.sha256').read_text().strip()
    assert signature(out/'PROTOCOL.md')==lock['protocol']
    ed=[];storage=[];components=[];rank=[];raw=[];tim=[];summary=[];stages=[];missing=[];segs=[]
    for d,z in lock['inputs'].items():
        ref=out/d/'FP16.json'
        if not ref.exists():missing.append(d);continue
        fp=load(ref)['retention'][0]['top10']
        input=load(d+'/INPUT.json')
        assert input['query']==z['test']['query']
        f=out/d/'SAQ_PLAN.json'
        group=['SMQ','RaBitQ','FP16','SAQ8','SAQfit',*[f'MRQ{x}' for x in z['mrq']],'MRQ+']
        if f.exists() and load(f)['best'] and load(f)['best']['segments']==load(f)['default']['segments']:group.remove('SAQfit')
        for m in group:
            key=dict(dataset=d,method=m,device='GPU' if m in group[:3] else 'CPU')
            path=out/d/(m+'.json');base=dict(key)
            if not path.exists():missing.append(f'{d}/{m}')
            else:
                a=load(path)
                extra0=extra(d,m,a,z)
                if m=='SMQ':assert extra0['resident_bytes']==z['bytes']
                if m=='RaBitQ':assert extra0['resident_bytes']==z['meta']['cap_bytes']
                if m.startswith('SAQ'):
                    plan=load(f)['default' if m=='SAQ8' else 'best']
                    assert extra0['resident_bytes']==plan['bytes'] and a['segments']==plan['segments']
                    if m=='SAQfit':assert extra0['vs_smq_bytes']<=0
                    for j,(k,l) in enumerate(a['segments']):
                        segs.append(dict(key,segment=j,dims=k,bits=l,levels=2**l,payload_bits=k*l,nominal=a['nominal']))
                storage.append(dict(key,**extra0))
                components.extend(dict(key,part=k,bytes=v) for k,v in a['inventory'].items())
                base.update(extra0,nmse=a['nmse'],original_nmse=a['original'])
                for name,err in a['errors'].items():
                    assert err['n']==(100000 if name=='random' else z['test']['batch']*(10 if name=='near10' else 100))
                    ed.append(dict(key,pairs=name,**err,residual_nmse=a['nmse'],original_nmse=a['original']))
                    base[name]=err['rmse']
                for name,items in [('full',a['retention']),('head',a.get('head',[]))]:
                    assert len(items) in [0,4]
                    if items:
                        assert [r['R'] for r in items]==[32,64,128,256]
                        assert np.all(np.diff([r['hits'] for r in items])>=0)
                    for r in items:
                        assert 0<=r['retained']<=r['route'] and r['route']==load(ref)['retention'][0]['route']
                        rank.append(dict(key,representation=name,C=64,L=16 if name=='head' and d=='GIST' else 32 if name=='head' else None,
                                scans=input['scans'],**r,fp16_loss_pp=100*(fp-r['top10']) if name=='full' else None))
                base.update(recall=a['retention'][0]['top10'],top32=a['retention'][0]['retained'])
            for b in [1,2]:
                files=sorted((out/d).glob(m+f'_B{b}_?.json'))
                if len(files)!=6:missing.append(f'{d}/{m}/B{b}');continue
                rec=[load(h) for h in files]
                assert [r['trial'] for r in rec]==list(range(6))
                for r in rec:
                    raw.append({**{k:v for k,v in r.items() if k not in ('stages','coverage')},**r['stages']})
                times=np.array([r['seconds'] for r in rec[1:]])
                peak='nvml_peak_mib' if key['device']=='GPU' else 'rss_peak_mib'
                q25,med,q75=np.quantile(times,[.25,.5,.75])
                tim.append(dict(key,window=b,n=5,mean_s=times.mean(),sd_s=times.std(ddof=1),median_s=med,q25=q25,q75=q75,
                      vectors_s=z['meta']['nonzero_n']/med,highest_MiB=max(r[peak] for r in rec[1:]),meter=peak))
                base['B'+str(b)]=med
                for stage in rec[1]['stages']:
                    ts=np.array([r['stages'][stage] for r in rec[1:]])
                    stages.append(dict(key,window=b,stage=stage,median_s=np.median(ts),mean_s=ts.mean(),sd_s=ts.std(ddof=1)))
                    if stage in ('selector','encode'):base[stage]=np.median(ts)
            summary.append(base)
    for name,table in [('MAIN',summary),('STORAGE',storage),('STORAGE_PARTS',components),('RAW_TRIALS',raw),
              ('ENCODING_TIME',tim),('STAGES',stages),('CANDIDATE_RETENTION',rank),('ERROR_SUMMARY',ed),('SAQ_SEGMENTS',segs)]:write(name,table)
    audit=dict(configurations=len(storage),trials=sum(r['trial']>0 for r in raw),warmups=sum(r['trial']==0 for r in raw),missing=missing,
               complete=not missing,rows=len(rank),error_rows=len(ed),gpu_ids=sorted(set(r['device'] for r in raw if r['device']!='CPU')),
               smoke=[load(k) for k in ['SMOKE_GPU.json','SMOKE_CPU.json']],nonproduction=True)
    save('AUDIT.json',**audit)
    print('configurations',len(storage),'missing',len(missing),'trials',len(raw))
    return summary,rank,missing
if __name__=='__main__':
    summary,rank,missing=collect()
    if not missing:
        from paper import generate
        generate(summary,rank,missing)
