"""Independent offline consistency checks for the archived experiment."""
from .common import *
def reuse():
    rows=[]
    for src,n in [('ERROR_SUMMARY',96),('CANDIDATE_RETENTION',144),('STORAGE',32)]:
        file=ref.P9/(src+'.csv')
        data=table(file)
        assert len(data)==n and set(r['dataset'] for r in data)==set(DSETS)
        for m in sorted({r['method'] for r in data}):
            subset=[r for r in data if r['method']==m]
            rows.append(dict(file=str(file.relative_to(ROOT)),sha256=sha(file),method=m,rows=len(subset),
                        datasets=sorted({r['dataset'] for r in subset}),
                        evidence='seed100 identical index and estimator' if m=='SMQ' else 'historical comparator, original budget/device'))
    write('REUSE_MANIFEST',rows)

def trials(d):
    projections=[]
    for win,ms in [('B1','A0 A2 N'),('B2','A0 A1 A1B A2 A4 N'),('B3','A0 A4 N')]:
        for j in range(7):
            slot=j if win=='B3' and j in range(1,6) else 1
            old=ref.locked(d+f'/P_{slot}')
            source=locked(d+f'/verify_{slot}')['checks']
            fixed_n=locked(d+'/B1_0_N')['labels']
            for k,m in enumerate(ms.split()[::1 if j%2 else -1]):
                key=d+f'/{win}_{j}_{m}'
                t=locked(key)
                assert t['j']==j and t['order']==k and t['window']==win
                if not t['valid']:continue
                assert t['seconds']>0 and sum(t['inventory'].values())==t['bytes']
                assert t['peak']['samples']>0 and 0<t['peak']['nvml_peak_mib']<=32768
                if m=='N':
                    if win!='B3':assert t['labels']==fixed_n
                    else:assert t['seed']==137
                    continue
                assert t['seed']==slot+99 and t['hashes']==old['hashes']
                assert t['bytes']==old['bytes'] and t['s']==old['s']
                for field in ['centers','labels','pca','offsets','mapping','originals']:
                    assert old[field]==t[field],(key,field)
                if win=='B1':continue
                if win=='B3':assert t['part']['ntrain']==512000
                log=t['log']
                assert log['decision']==source['A0']['decision']
                assert log['decision']['bytes']==t['bytes']
                work=log.get('work',[])
                assert len(work) in [0,len(log['visits'])]
                for l,v in enumerate(log['visits']):
                    n=v['projected_rows'];h=v['h']
                    if work:
                        u=work[l]
                        assert u['rows']==n and u['h']==h
                        assert u['calls'] in (0,(n+32767)//32768)
                    else:
                        u=dict(rows=n,hit=0,calls=(n+32767)//32768,row_cols=n*h)
                    projections.append(dict(key=key,dataset=d,seed=99+slot,window=win,method=m,round=j,
                        warmup=j==0,visit=l+1,h=h,limit=v['maxC'],rows=n,base_matmuls=u['calls'],
                        evaluated_columns=u['row_cols']//n,residual_hits=u['hit'],
                        saved_projection_flops=2*sum(t['s'])*(n*h-u['row_cols']),
                        projection_ms=v['project']*1e3,scan_pairs=v['pairs'],candidate_shapes=v['n_shapes'],
                        local_replay_rows=v['encoded'],replays=v['n_replayed']))
    return projections

def extra():
    reuse()
    write('VISITS',sum((trials(d) for d in DSETS),[]))
    checks=[]
    for d in DSETS:
        for j in range(1,6):
            v=locked(d+f'/verify_{j}')['checks']
            refproof=ref.locked(d+f'/EQ_{j}')
            for m in ['A0','full','hybrid']:
                t=v[m]
                assert t['history_sha']==refproof['old_history_sha']
                assert t['proof_sha']==refproof['new']['replay_proof_sha']
                assert t['traces']==v['A0']['traces']
                assert t['decision']==v['A0']['decision']
                checks.append(dict(dataset=d,seed=99+j,method=m,history=t['history_sha'],proof=t['proof_sha'],
                              trace=hashobj(t['traces']),windows=len(t['traces'])))
        p=locked(d+'/ANN')
        assert p['uid']==locked(d+'/GPU')['uid']
        assert len(p['old'])==len(ref.locked(d+'/QUERY_1')['results'])
        for row in p['raw']:
            assert len(row['hits'])==row['batch']==(10000 if d=='COHERE' else 1000)
            assert sum(row['hits'])==round(10*row['batch']*row['recall'])
            assert np.min(row['raw'])>0
    write('TRACE_HASHES',checks)
    pairs=[]
    for j in range(7):
        t=locked(f'DEDUP_{j}')['rows']
        assert ''.join(v['method'] for v in t)==('NP' if j%2 else 'PN')
        for x in t:
            m=x['method']
            b=next(v for v in ref.locked('DEDUP_1')['rows'] if v['method']==m)
            row=dict(round=j,method=m,ready=x['ready'],flags_match_p95=x.get('flags_hash')==b.get('flags_hash'),
                cold_hot_disagreements=x['cold_hot_disagreements'],bytes_match=x['index_bytes']==b['index_bytes'],
                gpu_verify_bytes=x['gpu_verify_bytes'])
            if m=='P':
                row.update(fields=x['hashes']==b['hashes'],s=x['s'],labels=x['labels']==b['labels'])
            assert x['uuid']==locked('COHERE/GPU')['uid']
            pairs.append(row)
    write('DEDUP_MATCH',pairs)
    return dict(replay_records=len(checks),dedup_index_matches=sum(bool(r.get('fields')) for r in pairs[2:]),
             dedup_same_flags=sum(r['flags_match_p95'] for r in pairs[2:]),
             dedup_cold_hot_differences=sum(r['cold_hot_disagreements'] for r in pairs[2:]))
