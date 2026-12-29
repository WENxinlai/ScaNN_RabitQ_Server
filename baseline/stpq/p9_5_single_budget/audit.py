from .common import *
from .seal import check
import subprocess

def audit():
    check()
    assert sha(OUT/'PROTOCOL.md')==locked('LOCK')['protocol']
    assert sha(OUT/'CANDIDATE_SPACE.csv')==locked('LOCK')['candidates']
    assert sha(P9/'SHA256SUMS')==locked('LOCK')['p9']
    subprocess.run(['sha256sum','--quiet','-c','SHA256SUMS'],cwd=P9,check=True)
    src=[]
    for root,commit in [(old.OUT,'17b04a4f'),(FE,'4e6cca0b'),(P9,'f21d024b')]:
        subprocess.run(['git','diff','--quiet',commit,'--',str(root),str(CODE.parent/root.parent.name)],check=True)
        for k,h in read(root/'AUDIT.json').get('artifacts',{}).items():assert sha(root/k)==h
        for f in root.iterdir():
            if f.suffix in ('.csv','.json','.md'):
                src.append(dict(source=str(f.relative_to(ROOT)),commit=commit,sha256=sha(f),scope='historical audit'))
    for k,v in sourcefiles().items():src.append(dict(source=k,sha256=v,scope='locked implementation'))
    for d in DATASETS:
        for j in range(1,6 if d in CORE else 2):
            r=hist(d,j)
            src.append(dict(source=str(old.CACHE/d/r['state']),sha256=r['state_hash'],scope='frozen state',dataset=d,seed=99+j))
        for stage in ('BASE','QUERY'):
            rec=locked(d+'/'+stage+'_DONE')
            assert rec['uid']==locked(d+'/BASE_DONE')['uid']
            if stage=='QUERY':assert rec['start']>locked('SELECTOR_LOCK')['time']
        if d in CORE:
            for j in range(1,6):
                t=locked(f'{d}/P_{j}')
                assert sha(CACHE/d/t['state'])==t['state_hash']
                assert t['uid']==locked(f'{d}/N_{j}')['uid']==locked(d+'/BASE_DONE')['uid']
                if t['s']:
                    assert tuple(t['s']) in smq.legal(sum(t['s']),8)
                    assert t['bytes']==t['log']['decision']['bytes']==sum(t['inventory'].values())
                q=locked(f'{d}/QUERY_{j}')
                for row in q.get('raw',[]):
                    assert np.shape(row['raw'])==(10,3)
                    assert abs(row['qps']-row['batch']/np.median(np.mean(row['raw'],1)))<1e-6
            q=locked(f'{d}/QUERY_1')['quant']
            src.append(dict(dataset=d,seed=100,source=str((P9/d/'SMQ.json').relative_to(ROOT)),
                sha256=sha(P9/d/'SMQ.json'),scope='P9 SMQ representation metrics, retention and B1' if q['reuse'] else 'historical only'))
    write('REUSE_MANIFEST',src)
    def get(n):return table(OUT/(n+'.csv'))
    cc=get('CANDIDATE_SPACE');eq=get('EQUIVALENCE');ann=get('QUERY_REGRESSION')
    b=get('BUILD_TRIALS');dd=get('DEDUP_TRIALS');hist30=get('HISTORY_30')
    assert len(b)==78 and len(dd)==24 and len(eq)==20 and len(hist30)==30 and len(cc)==10
    assert len(get('LAION_BOUNDARY'))==6 and len(get('THRESHOLD_DIAGNOSTIC'))==10
    assert len(get('QUANT_REGRESSION'))==len(get('BUILD_SUMMARY'))==4
    assert sum(x['seed']=='100' for x in ann)==6
    for path0,n in [('P',20),('N',20),('B2',20),('G',5)]:
        assert sum(x['path']==path0 and x['j']!='0' for x in b)==n
    times=[locked(d+'/'+stage+'_DONE') for d in DATASETS for stage in ['BASE','QUERY']]+[locked('DEDUP_DONE')]
    for file in OUT.rglob('*.sha256'):locked(str(file.relative_to(OUT).with_suffix('')))
    assert all(len(list((OUT/'figures').glob('*.'+ext)))>=3 for ext in ('png','pdf'))
    for x in b:
        r=locked(f"{x['dataset']}/{x['path']}_{x['j']}")
        assert float(x['seconds'])==r['seconds']>0 and r['ready']
        assert int(x['bytes'])==sum(r['inventory'].values())
    for r in ann:
        row=locked(r['dataset']+'/QUERY_1')
        for tag in ('','N_'):
            v=next(a for a in row['raw'] if bool(a['s'])==(not tag) and a['C']==int(r[tag+'C']) and (tag or a['R']==int(r['R'])))
            assert sum(v['hits'])/(10*len(v['hits']))==float(r[tag+'recall'])
            assert float(r[tag+'qps'])==v['qps']
    for r in get('BUILD_SUMMARY'):
        ds=r['dataset']
        pairs=[(locked(f'{ds}/P_{j}'),locked(f'{ds}/N_{j}')) for j in range(1,6)]
        assert all(s['order']!=n['order'] and n['seed']==137 for s,n in pairs)
        assert np.median([s['seconds']/n['seconds'] for s,n in pairs])==float(r['P_N_median'])
    for r in get('DEDUP_REGRESSION'):
        samples=[{v['method']:v for v in locked(f'DEDUP_{j}')['rows']} for j in range(1,6)]
        k=r['window']+'_s'
        assert all(v['P']['gpu_verify_bytes']==v['N']['gpu_verify_bytes'] for v in samples)
        if r['all_pass']=='True':
            assert np.median([v['N'][k]/v['P'][k] for v in samples])==float(r['speedup_median'])
    assert all((OUT/n).is_file() for n in ('REPORT.md','ALGORITHM.md','METHOD.md','PAPER_CLAIMS.md'))
    failed=[p.name for p in sorted((OUT/'logs').glob('*.log')) if 'AxisError' in p.read_text()]
    status=dict(execution='PASS',locked=sha(path('LOCK')),selector=sha(path('SELECTOR_LOCK')),
        budget_comparisons=sum(r['same_order']==r['same_stats']=='True' for r in cc),
        equivalence=sum(r['pass_all']=='True' for r in eq),
        gpu_worker_hours=sum(x['end']-x['start'] for x in times)/3600,
        worker_span_s=max(x['end'] for x in times)-min(x['start'] for x in times),
        timing_scope='Completed worker intervals including JIT, loading and validation. Excludes failed attempts, between-worker gaps and launch overhead.',
        recovery=dict(logs=failed,reason='Mapping passed instead of per-point timings to native_observation. No query checkpoint saved before failure. Repeated only incomplete groups.'),
        all_same_seed_ID_points=sum(sum(v['old_rebuilt']==v['new_snapshot']==v['fresh'] for v in locked(f'{d}/QUERY_{j}')['ids']) for d in CORE for j in range(1,6)),
        budget_resident_below_N=sum(locked(f'{d}/P_{j}')['bytes']<locked(f'{d}/N_{j}')['bytes'] for d in CORE for j in range(1,6)),
        threshold_checks=len(get('THRESHOLD_POINTS')),threshold_pass=sum(x['passed']=='True' for x in get('THRESHOLD_POINTS')),
        observed_laion_points=sum(len(locked(d+'/DH_'+v).get('results',[])) for d in DATASETS[4:] for v in ('8','9.75')),
        devices=sorted({x['uid'] for x in times}),formal_builds=40,formal_B2=20,formal_diagnostic=5,formal_cold_hot=20,
        ANN_pass=sum(x['passed']=='True' and x['seed']=='100' for x in ann),
        dedup_pass=sum(x['all_pass']=='True' for x in get('DEDUP_REGRESSION')),
        historical_joint=sum(x['eligible']==x['historical_joint']=='True' for x in hist30),
        P9_reused=sum(x['source']=='P9' for x in get('QUANT_REGRESSION')),
        rejected_LAION=sum(x['status']=='REJECT' for x in get('LAION_BOUNDARY')),
        correction='DEEP EQ raw split compares tuple to list. Compare serialized triple to both legacy outputs. No decision or index changed.',
        initial_build_script='b0809596dfddef7752b0f6b8ba8e27a4158f45c428d5e11fcc3ec6ff54290233',
        code={f.name:sha(f) for f in CODE.iterdir() if f.is_file()})
    dump(OUT/'AUDIT.json',status)
    (OUT/'SHA256SUMS').write_text(''.join(f'{sha(p)}  {p.relative_to(OUT)}\n' for p in sorted(OUT.rglob('*')) if p.is_file() and p.name!='SHA256SUMS'))
    print({k:v for k,v in status.items() if k!='code'})
if __name__=='__main__':audit()
