"""Separate validation of measured outputs, decision provenance and process exit."""
from .common import *
from baseline.stpq.p7_5_auto_split.audit import measured
from PIL import Image
def inspect(d):
    loc=OUT/d;dev=read(loc/'DEVICE.json')['uuid'];sel=lock75('SELECTOR_LOCK')
    initial=lock75()
    i=lock75(d+'/INPUT');assert initial['inputs'][d]==i
    assert group(d) not in {group(t) for t in initial['folds'][group(d)]['train']}
    for k in ('partition','pca'):assert sha(i[k])==i[k+'_sha256']
    test=read(loc/'TEST_READ.json')
    assert test['time']>sel['time'] and test['lock']==sha(OUT/'SELECTOR_LOCK.json')
    assert test['query']==initial['formal'][d]['query_hash'] and test['gt']==initial['formal'][d]['gt_hash']
    for stage in ['preflight','dev0','dev1','dev2','verify','fresh']:
        info=read(loc/('ACCESS_'+stage+('' if stage=='fresh' else '.py')+'.json'))
        keys=['base','base_ids']+([] if stage=='fresh' else ['partition','pca'])
        assert set(info['files'])=={i[k] for k in keys if k in i}
        assert info['time']<test['time']
    assert all(read(x)['uuid']==dev for x in loc.glob('*.done'))
    z=read(loc/'VERIFIED.json');assert z['all_replay_equal'] and z['code']==sha(CODE/'prefix.py')
    assert z['s']==sel['decisions'][d]['V2']['s']
    assert [r[2] for r in read(loc/'BOUNDARY.json')['cases']]==[0,2,1]
    for n in range(3):
        cal=read(loc/f'CAL_{n}.json')
        assert all(r['uuid']==dev and r['seconds']>0 for r in cal)
        assert {r['trial'] for r in cal if r['method']=='V2'}==set(range(6))
        for row in cal:
            if row['method']=='V2':
                assert row['decision']['s']==z['s']
                assert len(row['tiers'])==(2 if z['tier']!=1 else 1)
    grid={(tuple(s),tc,r) for s in sel['reference'][d] for tc in TCS for r in i['R'] if tc*i['L']>=r}|{((),tc,0) for tc in TCS}
    base=set();aux=set()
    for path in (p7.OUT/d/'curve').glob('*.json'):
        base.update(measured(path,p7.CACHE/d/(path.stem+'_hits.npz'),i['batch'],read(p7.OUT/d/'DEVICE.json')['uuid'],i['meta'],True))
    for folder,o in [('new',base),('diagnostics',aux)]:
        for path in (prev.OUT/d/folder).glob('*.json'):
            k=measured(path,prev.CACHE/path.relative_to(prev.OUT).with_suffix('.npz'),i['batch'],read(prev.OUT/d/'DEVICE.json')['uuid'],i['meta'])
            assert not k&base
            o.update(k)
    assert grid==base
    def verify(path):
        return measured(path,CACHE/path.relative_to(OUT).with_suffix('.npz'),i['batch'],dev,i['meta'])
    plan=lock75(d+'/RETEST');pts=verify(loc/'PAIRED.json')
    assert pts=={(tuple(s),tc,r) for s,tc,r in plan['points']} and pts<=grid
    assert plan['time']<read(loc/'PAIRED.json')['time']
    ref=plan['requests'][0]['choices']['reference']
    fresh=builds=0;seen_trials=0
    for j in range(6):
        v=lock75(f'{d}/BUILD_{j}');assert v['time']<test['time'] and v['uuid']==dev and v['base']==i['base_hash']
        by={x['way']:x for x in v['paths']}
        a=by['auto'];assert a['ready']==('manual' in by)
        assert all(x['seconds']>0 for x in by.values())
        if a['ready']:
            assert by['manual']['s']==a['s']
            assert a['resident']==by['manual']['resident']==resident(i['meta'],a['s'])<=a['selection']['tiers'][-1]['cap']
        if not j:continue
        builds+=len(by)
        assert sha(CACHE/d/f'state_{j}.npz')==a['state_hash']
        want={tuple(s) for s in (a['s'],a['V0']['s'],ref) if s};seen=set()
        for path in (loc/f'fresh_{j}').glob('*.json'):
            keys=verify(path);s=next(iter(keys))[0]
            assert keys=={(s,tc,r) for tc in TCS for r in i['R'] if tc*i['L']>=r}
            assert s not in seen
            seen.add(s);fresh+=len(keys)
        assert seen==want
        seen_trials+=1
    return dict(device=dev,grid=len(grid),diagnostic=len(aux),retest=len(pts),fresh=fresh,builds=builds,rebuilds=seen_trials,test_read=test['time'])
def run():
    a=lock75();s=lock75('SELECTOR_LOCK')
    assert sha(OUT/'EXPERIMENT_LOCK.json')==s['initial'] and sha(OUT/'PROTOCOL.md')==a['protocol']
    assert sha(OUT/'PARAMETERS.json')==a['params'] and sha(p7.CACHE/'encoder.so')==a['p7_encoder']
    assert sha(p7.CODE/'model.py')==a['p7_model'] and sha(prev.OUT/'AUDIT.json')==a['prev']
    for k,v in s['code'].items():assert sha(CODE/k)==v
    for file in OUT.rglob('*.sha256'):assert file.read_text().strip()==sha(file.with_suffix('.json'))
    historical=[]
    for run in [p7,prev]:
        old=read(run.OUT/'AUDIT.json')
        for root,key in [(run.CODE,'code'),(run.OUT,'artifacts'),(ROOT,'cache')]:
            assert all(sha(root/k)==v for k,v in old[key].items())
            historical.append([str(root),key,len(old[key])])
    checks={d:inspect(d) for d in DATASETS}
    total={k:sum(x[k] for x in checks.values()) for k in ('grid','diagnostic','retest','fresh','builds','rebuilds')}
    print(total)
    assert total['grid']==s['total']==2839 and total['diagnostic']==409 and total['fresh']<=4005 and total['retest']<=90
    assert total['builds']<=105 and total['rebuilds']==35
    for key,count in [('GRID',2839),('MAIN',15),('TARGETS',90),('BUILD_TRIALS',35),('FRESH_TARGETS',225),('FRESH_TRIALS',105),('V3',56)]:
        assert len(table(OUT/(key+'.csv')))==count,key
    for f in OUT.rglob('*.csv'):
        assert not any(str(x).lower() in ('inf','+inf','-inf','nan') for row in table(f) for x in row.values()),f
    fig=list((OUT/'figures').glob('*.png'));assert len(fig)>=6
    for path in fig:
        with Image.open(path) as im:im.verify()
        assert path.with_suffix('.pdf').read_bytes().startswith(b'%PDF')
    detail=table(OUT/'REBUILD_75.csv')
    assert len(detail)==75
    assert sum(x['combined_status']=='PASS' for x in detail)==sum(int(x['fresh90']) for x in table(OUT/'BY_SPLIT.csv'))
    for row in table(OUT/'CUMULATIVE_FRESH.csv')+table(OUT/'CUMULATIVE.csv'):
        if row['state']=='N/A':continue
        delta=float(row['delta_build']);saving=float(row['seconds_per_query_saved'])
        for n in (100000,1000000,10000000):
            assert abs(float(row['saved_'+str(n)])-n*saving+delta)<1e-8
        if row['first']:
            point=int(row['first'])
            assert delta-point*saving<=1e-10 and (point==0 or delta-(point-1)*saving>0)
    git=lambda *args:subprocess.check_output(['git',*args])
    assert git('rev-parse','HEAD').decode().strip()==a['git']
    assert hashlib.sha256(git('diff','--binary','HEAD','--')).hexdigest()==a['original_diff']
    workers=set(str(read(f)['pid']) for f in OUT.glob('*/*.done'))
    alive=set(subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).split())
    assert not alive&workers
    def hashes(r,files):return {str(f.relative_to(r)):sha(f) for f in files if f.is_file() and f.name!='AUDIT.json' and not f.name.startswith('preflight_')}
    dump(OUT/'AUDIT.json',dict(execution='PASS',acceptance=table(OUT/'ACCEPTANCE.csv'),time=time.time(),git_start=a['git'],totals=total,
        devices=checks,historical_integrity=historical,original_diff=a['original_diff'],workers_remaining=sorted(alive&workers),
        limitations=['No same-rebuild native query measurements. Cumulative estimates are scenarios.',
        'Initial widening failed replay identity. Rejected traces preserved. Head carry disabled.',
        'Archived frozen grid identified by source, transform, binary, workpoint and hit hashes. No saved full index blobs.'],
        code=hashes(CODE,CODE.glob('*')),artifacts=hashes(OUT,OUT.rglob('*')),cache=hashes(ROOT,CACHE.rglob('*.npz'))))
if __name__=='__main__':run()
