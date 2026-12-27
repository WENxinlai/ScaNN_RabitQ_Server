from .metrics import *
from collections import Counter
def audit():
    pre=locked('LOCK');ver=locked('DECISION_LOCK');seal_all=locked('INDEX_LOCK')
    io=locked('IO_LOCK')
    assert io['decision']==sha(path('DECISION_LOCK'))
    assert all(sha(CODE/k)==h for k,h in io['code'].items())
    assert sha(OUT/'PROTOCOL.md')==pre['protocol']
    assert all(sha(CODE/k)==h for k,h in pre['codes'].items())
    assert ver['protocol']==sha(path('LOCK')) and seal_all['version']==sha(path('DECISION_LOCK'))
    assert pre['time']<ver['time']<seal_all['time']
    assert all(sha(ROOT/k)==h for k,h in old8.locked('EXPERIMENT_LOCK')['inherited'].items())
    assert not subprocess.call(['git','diff','--quiet',PARENT,'--',str(old8.CODE),str(P8)])
    for p in OUT.rglob('*.sha256'):assert sha(p.with_suffix('.json'))==p.read_text().strip()
    checks=Counter()
    assert sha(path('MODEL'))==pre['model'] and sha(P8/'EXPERIMENT_LOCK.json')==pre['inherited']
    assert len({read(OUT/d/'DEVICE.json')['uuid'] for d in DATASETS})<=7
    for d in DATASETS:
        cfg=locked(d+'/INPUT');i=cfg['input'];cap=i['meta']['cap_bytes']
        assert sha(path(d+'/INPUT'))==pre['inputs'][d]['config']
        assert sha(path(d+'/DEV'))==ver['source'][d]
        assert locked(d+'/TEST')['time']>seal_all['time']
        assert locked(d+'/TEST')['index']==sha(path('INDEX_LOCK'))
        uuid=read(OUT/d/'DEVICE.json')['uuid']
        whitelist={str(Path(i[k]).absolute()) for k in ('base','base_ids') if k in i}
        assert set(locked(d+'/DEV')['reads'])==whitelist
        for mode in 'XY':
            rec=locked(d+'/DEV')[mode]
            assert rec['part']['ntrain']==(512000 if mode=='Y' else i['meta']['nonzero_n'])
            assert len(rec['parts'])==3
        assert locked(d+'/DEV')['X']['part']['initial']==locked(d+'/DEV')['Y']['part']['initial']
        for j in range(6):
            k=d+f'/BUILD_{j}';z=locked(k)
            assert set(z['reads'])==whitelist and z['uuid']==uuid
            assert z['version']==sha(path('DECISION_LOCK'))
            assert set(x['path'] for x in z['rows'])==set('NP' if z['alias_F'] else 'NFP')
            for row in z['rows']:
                checks['formal_attempts' if j else 'warmups']+=1
                if row['path']=='N':
                    assert row['bytes']==cap
                    continue
                rv=row['review'];s=row['s'];log=row['log']
                if s:
                    assert supported(s) and resident(i['meta'],s)==row['bytes']==sum(row['inventory'].values())
                    checks['over_cap']+=int(row['bytes']>(cap if log['tier']==1 else cap*6//5))
                else:checks['rejected_attempts']+=1
                if 'results' in rv:
                    assert log['tier']==2 and len(rv['results'])==2
                    assert len(set(rv['sample_ids']))==256 and set(rv['sample_ids']).isdisjoint(rv['initial_ids'])
                    assert len(rv['initial_ids'])==128
                    assert all(1<=len(p['points'])<=2 for p in rv['plan'])
                    assert all(0<t['fraction']<1 for t in rv['results'])
                    assert all(v['F']<=v['S']<=v['A']<=v['U'] for t in rv['results'] for v in t['rows'])
                    checks['review_calls']+=1
                if not rv['change']:assert s==log['decision']['s']
                else:
                    assert tuple(u-v for u,v in zip(s,log['decision']['s']))==(32,-96,64)
                    assert resident(i['meta'],s)==resident(i['meta'],log['decision']['s'])
                if row['path']=='P' and j:
                    assert z['seed']==SEEDS[j-1]
                    assert sha(CACHE/d/row['state'])==row['state_hash']
                    assert sha(path(k))==seal_all['decisions'][d][j-1]['digest']
            if not j:continue
            plan=locked(d+f'/T{j}_PLAN')
            assert plan['time']>seal_all['time']
            if d.startswith('LAION'):assert not plan['expanded']
            assert len(plan['final'])==len(i['targets'])
            assert all((r['C'],r['R']) in old8.points(i) for r in plan['grid'])
            assert len(plan['grid'])==len({(tuple(r['s']),r['C'],r['R']) for r in plan['grid']})
            if j==1:
                assert len(plan['grid'])==len({tuple(x) for x in plan['shapes'].values() if x})*len(old8.points(i))
            seen=observed(d,j)
            assert set(seen)=={(tuple(s),c,r) for _,s,c,r in plan['points']}
            assert locked(d+f'/T{j}_PAIRED')['time']>plan['time']
            for s,tc,r in seen:
                if r:assert (tc,r) in old8.points(i)
            if j>1 and not plan['expanded']:
                a=locked(d+'/T1_PLAN')
                for v in plan['grid']:
                    eligible=[(target['selected'][method] or [[],2000,max(i['R'])])[-2:] for target in a['final']
                              for method,s in plan['shapes'].items() if s==v['s']]
                    assert any(v['R']==r and abs(TCS.index(v['C'])-TCS.index(tc))<=1 for tc,r in eligible)
            checks['plans']+=1
        assert sum(locked(d+f'/T{j}_PLAN')['expanded'] for j in range(1,6))<=1
        for p in (OUT/d).glob('*.json'):
            rec=read(p)
            if not isinstance(rec,dict) or 'hits_hash' not in rec or not rec['rows']:continue
            assert rec['uuid']==uuid
            with np.load(CACHE/d/p.with_suffix('.npz').name) as z:h=z['hits']
            assert ah(h)==rec['hits_hash']
            for v,row in zip(h,rec['rows'],strict=True):
                assert len(v)==i['batch'] and v.max()<=10 and v.sum()==row['hit_total']
                assert row['recall']==v.sum()/(10*len(v))
                t=np.asarray(row['raw']);assert t.shape==(10,3) and t.min()>0
                assert np.isclose(len(v)/np.median(t.mean(1)),row['qps'])
                checks['checked_timings']+=30
        checks['same_partition_checks']+=sum(locked(d+'/DIAG')[k]['p8_match'] for k in 'XY')
    volumes=read(OUT/'VOLUME.json')
    assert volumes['first_new']<=801 and volumes['holdout_new']-volumes['expansion']<=540 and volumes['expansion']<=576
    assert volumes['paired']<=165 and volumes['control_new']<=42 and volumes['route_new']<=182 and volumes['rerank']<=18
    assert len(readcsv(OUT/'REQUESTS_75.csv'))==75 and len(readcsv(OUT/'INSTANCES_35.csv'))==35
    assert len(readcsv(OUT/'MAIN.csv'))==15 and len(readcsv(OUT/'BUILD_TRIALS.csv'))==35
    assert all(x['match']=='True' for x in readcsv(OUT/'EQUAL_BYTES.csv'))
    assert checks['formal_attempts']<=105 and checks['warmups']<=21
    assert checks['plans']==35 and len(readcsv(OUT/'SEED_REVIEW.csv'))==75
    assert all(abs(sum(float(row[k]) for k in ['route','local','merge','rank'])-float(row['total']))<1e-10
               for row in readcsv(OUT/'STAGE_LOSSES.csv'))
    assert all(int(r['ntrain'])==(512000 if r['mode']=='Y' else int(locked(r['dataset']+'/INPUT')['input']['meta']['nonzero_n'])) for r in readcsv(OUT/'DEVELOPMENT.csv'))
    assert len(list((OUT/'figures').glob('*.png')))==len(list((OUT/'figures').glob('*.pdf')))>=3
    for ext in ('png','pdf'):
        assert all(p.stat().st_size>4000 for p in (OUT/'figures').glob('*.'+ext))
    files={str(k.relative_to(OUT)):sha(k) for k in OUT.rglob('*') if k.is_file() and k.name!='AUDIT.json' and 'logs' not in k.parts}
    dump(OUT/'AUDIT.json',dict(execution='PASS',base_commit=PARENT,prelock=sha(path('LOCK')),version=ver,
          counts=checks,volumes=volumes,acceptance=read(OUT/'GATES.json'),artifacts=files,
          cache=str(CACHE),code={p.name:sha(p) for p in CODE.iterdir() if p.is_file()},
          caveats=['Selection set is not independent validation','No extrapolation outside neighborhoods',
                   'Trial confidence intervals confound timing and seed variation','P8 host and process memory scopes apply']))
    print(dict(checks))
if __name__=='__main__':audit()
