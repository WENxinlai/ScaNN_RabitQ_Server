"""Validate locks, archived inputs, trial-level data and reported denominators."""
from .common import *
from .rules import test
from PIL import Image
import platform

def measured(path,file,batch,device,meta,historical=False):
    v=read(path)
    assert v['uuid']==device,path
    with np.load(file) as a:hits=a['hits']
    assert ah(hits)==v['hits_hash'] and hits.shape==(len(v['points']),batch)
    assert hits.min()>=0 and hits.max()<=10
    seen=set()
    for h,x in zip(hits,v['points']):
        key=tuple(x['s']),x['C'],x['R']
        assert key not in seen
        seen.add(key)
        t=np.array(x['raw'])
        assert t.shape==(10,3) and np.isfinite(t).all() and t.min()>0
        assert np.isclose(h.sum()/(batch*10),x['recall'],rtol=0,atol=1e-12)
        assert np.isclose(batch/np.median(t.mean(1)),x['qps'],rtol=1e-10)
        inv=v['inventory'] if historical else v['inventory']['_'.join(map(str,key[0])) or 'cuVS']
        b=sum(inv.values())
        if not historical:assert x['bytes']==b
        if key[0]:
            assert b==resident(meta,key[0]) and supported(key[0])
            assert x['recall']<=x['S']<=x['A']<=x['U']<=1
            assert abs(sum(x[k] for k in ('route_loss','local_loss','merge_loss','rerank_loss','recall'))-1)<1e-10
        else:assert b==meta['cap_bytes']
    return seen

def inspect(d,sel,initial,folds,partial):
    here=OUT/d;dev=read(here/'DEVICE.json')['uuid'];i=lock75(d+'/INPUT')
    assert i==initial['inputs'][d]
    assert group(d) not in {group(a) for a in folds['folds'][group(d)]['train']}
    assert all(sha(i[k])==i[k+'_sha256'] for k in ['partition','pca'])
    assert folds['trace_hashes'][d]==sha(here/'TRACE.json')
    tr=read(here/'TRACE.json')
    assert len(tr['samples'])==11 and len(set(tr['validation']['ids']))==256
    for ids in tr['samples']:
        assert len(set(ids['ids']))==ids['n'] and not (set(ids['ids'])&set(tr['validation']['ids']))
    proof=read(here/'TEST_READ.json')
    assert proof['time']>sel.get('resealed',sel['time'])
    assert proof['gt']==initial['formal'][d]['gt_hash'] and proof['query']==initial['formal'][d]['query_hash']
    assert proof['lock']==sha(OUT/'SELECTOR_LOCK.json')
    for stage in ['gpu','control','select75','rebuild']:
        a=read(here/('ACCESS_'+stage+'.py.json'))
        assert set(a['files'])=={i[k] for k in ['base','base_ids','pca','partition'] if k in i}
        assert a['time']<proof['time'] and read(here/(stage+'.done'))['uuid']==dev
    raw=read(here/'CALIBRATION.json')
    assert len(raw)==48 and all(z['seconds']>0 and z['uuid']==dev for z in raw)
    choices=lock75(d+'/DECISIONS');assert sel['decisions'][d]==choices
    for y in raw:
        if y['trial']:assert choices['choices'][str(y['budget'])][y['method']]['s']==y['decision']['s']
    eq=table(here/'EQUIVALENCE.csv')
    assert all(abs(float(z['diff_pp']))<=.05 and float(z['overlap'])==1 for z in eq)
    grid={(tuple(s),c,r) for s in sel['reference'][d] for c in TCS for r in i['R'] if c*i['L']>=r}
    grid.update(((),c,0) for c in TCS)
    actual=set();olddev=read(p7.OUT/d/'DEVICE.json')['uuid']
    for path in sorted((p7.OUT/d/'curve').glob('*.json')):
        actual.update(measured(path,p7.CACHE/d/(path.stem+'_hits.npz'),i['batch'],olddev,i['meta'],True))
    old=len(actual)
    def verify(path):
        return measured(path,CACHE/path.relative_to(OUT).with_suffix('.npz'),i['batch'],dev,i['meta'])
    for path in sorted((here/'new').glob('*.json')):
        more=verify(path)
        assert not actual&more
        actual.update(more)
    assert grid==actual
    ret=lock75(d+'/RETEST');keys=verify(here/'PAIRED.json')
    assert keys=={(tuple(s),c,r) for s,c,r in ret['points']} and keys<=grid
    assert ret['time']<read(here/'PAIRED.json')['time']
    ref=next(z['choices']['reference'] for z in ret['requests'] if z['budget']==120)
    total=0;count=0;nidx=0;nstages=0
    for j in range(6):
        t=lock75(d+f'/BUILD_{j}')
        assert t['base']==i['base_hash'] and t['uuid']==dev and t['time']<proof['time']
        by={x['way']:x for x in t['paths']}
        assert all(x['seconds']>0 for x in t['paths']) and by['cuVS']['ready']
        a=by['auto'];assert a['ready']==('manual' in by)
        if a['ready']:
            assert a['s']==by['manual']['s']
            assert a['resident']==by['manual']['resident']==resident(i['meta'],a['s'])<=i['meta']['cap_bytes']*120//100
        if not j:continue
        count+=len(t['paths'])
        assert sha(CACHE/d/f'state_{j}.npz')==a['state_hash']
        needed={tuple(s) for s in [a['s'],a['p7']['s'],ref] if s}
        seen=set()
        for path in (here/f'fresh_{j}').glob('*.json'):
            v=verify(path);s=next(iter(v))[0]
            assert v=={(s,c,r) for c in TCS for r in i['R'] if c*i['L']>=r}
            assert s not in seen
            seen.add(s);nidx+=1;total+=len(v)
        if not partial:assert needed<=seen and len(seen-needed)<=1
        nstages+=int(needed<=seen)
    if not partial:assert read(here/'formal75.done')['uuid']==dev
    return dict(uuid=dev,old=old,extended=len(actual),paired=len(keys),formal_builds=count,fresh_points=total,
                fresh_indexes=nidx,complete_trials=nstages,prefix_tests=len(eq),test_read=proof['time'],archive_gpu=olddev)
def run(partial=False):
    test()
    base=lock75();sel=lock75('SELECTOR_LOCK');folds=lock75('FOLDS')
    assert sha(OUT/'PROTOCOL.md')==base['protocol'] and sha(OUT/'EXPERIMENT_LOCK.json')==sel['initial']
    assert sha(OUT/'FOLDS.json')==sel['folds'] and sha(OUT/'PARAMETERS.json')==base['params']
    assert sha(p7.CODE/'model.py')==base['p7_model'] and sha(p7.CACHE/'encoder.so')==base['p7_encoder']
    assert sha(p7.OUT/'AUDIT.json')==base['p7']
    if (OUT/'SELECTOR_LOCK_V2.json').exists():
        v2=lock75('SELECTOR_LOCK_V2');recovery=lock75('RECOVERY')
        assert v2['previous']==sha(OUT/'SELECTOR_LOCK.json') and v2['recovery']==sha(OUT/'RECOVERY.json')
        assert recovery['old']==sel['code']['rebuild.py'] and recovery['new']==v2['code']['rebuild.py']
        assert all(v2[k]==sel[k] for k in sel if k!='code')
        sel=v2
    assert all(sha(CODE/k)==v for k,v in sel['code'].items())
    for file in OUT.rglob('*.sha256'):
        assert file.read_text().strip()==sha(file.with_suffix('.json'))
    original=read(p7.OUT/'AUDIT.json')
    for root,key in [(p7.CODE,'code'),(p7.OUT,'artifacts'),(ROOT,'cache')]:
        assert all(sha(root/f)==h for f,h in original[key].items())
    checks={d:inspect(d,sel,base,folds,partial) for d in DATASETS}
    totals={k:sum(x[k] for x in checks.values()) for k in ('old','extended','paired','formal_builds','fresh_points','fresh_indexes','complete_trials','prefix_tests')}
    print(totals,flush=True)
    assert totals['extended']==sel['total'] and totals['old']==2571 and totals['paired']<=240
    supplement=lock75('SUPPLEMENT')
    assert supplement['code']==sha(CODE/'supplement.py') and supplement['proxy']==sha(OUT/'PROXY_ABLATIONS.csv')
    extra=0
    for ds,ss in supplement['selected'].items():
        i=base['inputs'][ds]
        assert len(ss)<=2 and not any(s in sel['reference'][ds] for s in ss)
        for s in ss:
            path=OUT/ds/'diagnostics'/('_'.join(map(str,s))+'.json')
            if partial and not path.exists():continue
            assert read(path)['time']>supplement['time']
            obs=measured(path,CACHE/path.relative_to(OUT).with_suffix('.npz'),i['batch'],checks[ds]['uuid'],i['meta'])
            assert obs=={(tuple(s),c,r) for c in TCS for r in i['R'] if c*i['L']>=r}
            extra+=len(obs)
    if partial:return
    assert extra==supplement['n']<=534
    totals['diagnostic_only']=extra
    assert totals['complete_trials']==35 and totals['fresh_points']<=5340 and totals['formal_builds']<=105
    assert len(table(OUT/'GRID.csv'))==sel['total']
    assert len(table(OUT/'BUILD_TRIALS.csv'))==35 and len(table(OUT/'CONTROL_SUMMARY.csv'))==36
    for file in OUT.rglob('*.csv'):
        assert not any(str(v).lower() in ('inf','+inf','-inf','nan') for row in table(file) for v in row.values()),file
    images=list((OUT/'figures').glob('*.png'))
    assert len(images)>=6
    for f in images:
        with Image.open(f) as img:img.verify()
        assert f.with_suffix('.pdf').read_bytes().startswith(b'%PDF')
    assert len(table(OUT/'FRESH_TARGETS.csv'))==225 and len(table(OUT/'FRESH_TRIALS.csv'))==105
    assert len(table(OUT/'P7_LONG.csv'))==75
    assert len(table(OUT/'CALIBRATION_TRIALS.csv'))==280
    assert len(table(OUT/'TARGETS.csv'))==210
    assert all((OUT/file).stat().st_size>100 for file in ('METHOD.md','REPORT.md'))
    git=lambda *args:subprocess.check_output(['git',*args])
    assert git('rev-parse','HEAD').decode().strip()==base['git']
    digest=hashlib.sha256(git('diff','--binary','HEAD','--')).hexdigest()
    pre='1415e3ba5d70aa119cce7da1916f169c78f9ea630e3fb65fdf3678e9cbe3793a'
    if RUN=='run_20261226_01':assert digest==pre
    processes=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True)
    workers={str(read(f)['pid']) for f in OUT.glob('*/*.done')}
    assert not set(processes.split())&workers
    assert not any('baseline.stpq.p7_5_auto_split.' in line for line in subprocess.check_output(['ps','-eo','pid,comm,args'],text=True).splitlines()
                   if len(line.split())>=3 and line.split()[1].startswith('python') and int(line.split()[0])!=os.getpid())
    env=subprocess.check_output(['nvidia-smi','--query-gpu=name,uuid,driver_version','--format=csv,noheader'],text=True).splitlines()
    dump(OUT/'AUDIT.json',dict(status='PASS',git_start=base['git'],time=time.time(),totals=totals,checks=checks,
        execution='Checks passed. Method outcomes in ACCEPTANCE.csv.',acceptance=table(OUT/'ACCEPTANCE.csv'),
        start=base['start'],selector_time=sel.get('resealed',sel['time']),recovery=(OUT/'RECOVERY.json').is_file(),
        historical_reuse=dict(audit=base['p7'],code=True,results=True,hits=True),protected_tracked_diff=digest,devices=env,
        python=sys.version,executable=sys.executable,workers_released=True,figures=len(images),
        limitations=['38 historical misses have no restorable partition','Fresh references are small paired pools','Individual confidence intervals, no new query holdout','No post-evaluation selector feedback'],
        code={x.name:sha(x) for x in CODE.iterdir() if x.is_file()},
        cache={str(x.relative_to(ROOT)):sha(x) for x in CACHE.rglob('*.npz')},
        artifacts={str(x.relative_to(OUT)):sha(x) for x in OUT.rglob('*') if x.is_file() and x.name!='AUDIT.json' and 'logs' not in x.parts}))
if __name__=='__main__':run('--partial' in sys.argv)
