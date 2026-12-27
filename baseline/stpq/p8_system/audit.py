"""Independent checks on locks, clocks, hit counts, mappings and provenance."""
from .analysis import *
import hashlib,shutil,platform
from collections import Counter
def machine():
    import torch
    lib=CACHE/'extensions/stpq_p4_mode_a_fp16/stpq_p4_mode_a_fp16.so'
    cmd=PY.parent/'cuobjdump'
    sass=subprocess.check_output([str(cmd),'-sass',str(lib)],text=True)
    assert 'HMMA' in sass
    return dict(gpu_model='Tesla V100-SXM2-32GB', driver_observed='570.211.01' if RUN=='run_20261226_01' else None,
                python=sys.version,platform=platform.platform(),torch=torch.__version__,cuda=torch.version.cuda,
                primary=str(PY),appendix=str(ROOT/'.conda/envs/cuvs_env/bin/python'),
                compiler=subprocess.check_output([str(PY.parent/'nvcc'),'--version'],text=True),
                hmma_instructions_static=sass.count('HMMA'),fp16_so=sha(lib),
                quota_client=shutil.which('quota'),free_bytes=shutil.disk_usage(OUT).free,
                free_inodes=os.statvfs(OUT).f_favail)

def check_raw(d):
    exp=locked('EXPERIMENT_LOCK');s=locked('SELECTOR_LOCK')
    i=locked(d+'/INPUT')['input'];a=s['decisions'][d];dev=read(OUT/d/'DEVICE.json')['uuid']
    test=locked(d+'/TEST')
    assert test['query']==exp['formal'][d]['query_hash']
    assert test['lock']==sha(OUT/'SELECTOR_LOCK.json') and test['time']>s['time']
    assert sha(i['pca'])==i['pca_sha256'] and sha(i['partition'])==i['partition_sha256']
    assert locked(d+'/REPRODUCTION')['s']==a['Q']
    assert locked(d+'/NATIVE')['sha']==sha(CACHE/d/'N.npz')
    assert locked(d+'/Q_HISTORY')['sha']==sha(P76/'GRID.csv')
    assert locked(d+'/PROFILE')['end']<s['time']
    for j in range(6):
        t=locked(d+f'/BUILD_{j}')
        assert exp['time']<t['time']<s['time'] and t['uuid']==dev and t['base']==i['base_hash']
        assert ''.join(r['path'] for r in t['rows'])==('NQF','QFN','FNQ')[j%3]
        for r in t['rows']:
            assert r['ready'] and r['seconds']>0 and r['bytes']==sum(r['inventory'].values())
            if r['path']=='N':
                assert r['bytes']==i['meta']['cap_bytes']
                continue
            assert resident(i['meta'],r['s'])==r['bytes']
            if not j:continue
            assert sha(CACHE/d/r['state'])==r['state_hash']
            assert s['decisions'][d]['states'][j-1]['hash']==sha(OUT/d/f'BUILD_{j}.json')
    for part in 'FQ':
        w=locked(d+'/ROUTE_'+part)
        assert w['rows'][-1]['U']==1 and w['rows'][-1]['C']==2000
        assert w['rows'][-1]['scans']==i['meta']['nonzero_n']
        assert sha(w['file'])==w['state_hash']
    expected=set(points(i))
    for part in 'NQSF':
        name='Q_HISTORY' if part=='Q' else 'F_GRID' if part=='S' and a['F']==a['S'] else part+'_GRID'
        rec=locked(d+'/'+name)['rows']
        assert {(r['C'],r['R']) for r in rec}==({(c,0) for c in TCS} if part=='N' else expected)
    aux=locked(d+'/AUX')
    assert len(aux['rows'])==129
    if aux['history']:
        assert sha(aux['source'])==aux['sha']
    else:
        assert aux['uuid']==dev
        for row in aux['rows']:
            if 'error' in row:continue
            assert len(row['hits'])==2 and len(row['times'])==6
            assert np.isclose(row['batch']/np.mean(row['times']),row['qps'])
            assert row['recall']==np.mean(row['hits'])/(10*row['batch'])
    totals=Counter()
    for p in (OUT/d).rglob('*.sha256'):
        key=str(p.relative_to(OUT).with_suffix(''))
        raw=locked(key)
        if 'timing_s' not in raw:continue
        assert raw['uuid']==dev and raw['time']>test['time']
        if p.stem.endswith('_PAIRED'):
            assert locked(key.replace('_PAIRED','_PLAN'))['time']<raw['time']
        arrays=np.load(CACHE/(key+'.npz'))['hits']
        assert ah(arrays)==raw['hits_hash']
        for h,r in zip(arrays,raw['rows'],strict=True):
            assert len(h)==i['batch'] and h.max()<=10 and h.sum()==r['hit_total']
            assert r['recall']==int(h.sum())/(10*len(h))
            t=np.array(r['raw'])
            assert t.shape==(10,3) and np.all(t>0)
            assert np.isclose(r['qps'],len(h)/np.median(t.mean(1)),rtol=1e-10)
            if r['R']:
                assert r['U']>=r['A']>=r['S']>=r['recall']
                assert r['bytes']==resident(i['meta'],r['s'])
        group='frozen_grid' if p.stem.endswith('_GRID') else 'paired' if p.stem=='MAIN_PAIRED' else 'rebuilt_pairs' if p.stem.endswith('_PAIRED') else 'extra_rebuild_grid'
        totals[group]+=len(arrays)
    return dict(dataset=d,uuid=dev,**totals)

def main():
    e=locked('EXPERIMENT_LOCK');s=locked('SELECTOR_LOCK')
    assert sha(OUT/'PROTOCOL.md')==e['protocol']==s['protocol']
    assert sha(OUT/'MODEL.json')==e['hardware'] and sha(OUT/'CONTROLS.json')==e['controls']
    for k,v in e['inherited'].items():assert sha(ROOT/k)==v,k
    for stage in (e['implementation'],s['sources']):
        for k,v in stage.items():assert sha(CODE/k)==v,k
    per=[check_raw(d) for d in DATASETS]
    total={k:sum(r.get(k,0) for r in per) for k in ('frozen_grid','paired','rebuilt_pairs','extra_rebuild_grid')}
    assert total['frozen_grid']<=625 and total['paired']<=60 and total['rebuilt_pairs']<=225
    assert sum(int(r['observed']) for j,r in enumerate(rows('REBUILD_75')) if not any(
        (p['dataset'],p['trial'])==(r['dataset'],r['trial']) for p in rows('REBUILD_75')[:j]))<=4005
    for d in DATASETS:
        for req,obs in observations(d,'MAIN'):
            if obs['N']:
                r=obs['N'][0]
                assert all(target_ok(h,r['batch'],req['target']) for h in r['repeat_hits'])
    for k,n in {'MAIN':15,'GRID':892,'ROUTES':182,'REBUILD_75':75,'STABILITY':35,'BUILD_TRIALS':35,
                'MEMORY':105,'AUX_GRID':903,'DEEP_EVENTS':12}.items():assert len(rows(k))==n,k
    assert len(rows('DEDUP_GRID'))<=426
    for d in ['COHERE','LAION_S100']:
        z=locked(d+'/DEDUP')
        for j in range(6):
            assert locked(d+'/DEDUP_PLAN')['time']<locked(d+f'/DEDUP_{j}')['time']
        assert z['stamp']['stream']==[100,1000,8900]
        assert z['stamp']['cross_id_intersection']==0
    source={f.name:sha(f) for f in CODE.iterdir() if f.is_file()}
    duration=[]
    for f in sorted(OUT.glob('*/*.done')):
        done=read(f);started=int(done['log'].split('_')[-1].split('.')[0])/1e9
        duration.append(dict(dataset=f.parent.name,stage=f.stem,uuid=done['uuid'],pid=done['pid'],start=started,end=done['time'],
            elapsed_s=done['time']-started,log=done['log']))
    assert all(r['elapsed_s']>0 for r in duration)
    assert len(duration)==38, 'Missing completed workers'
    for d in DATASETS:
        assert len([r for r in duration if r['dataset']==d and r['stage'].startswith('aux')])==1
    for uuid in {r['uuid'] for r in duration}:
        v=sorted([r for r in duration if r['uuid']==uuid],key=lambda r:r['start'])
        assert all(a['end']<=b['start'] for a,b in zip(v,v[1:]))
    write('WORKERS',duration)
    manifest=[dict(path=str(f),size=f.stat().st_size,sha256=sha(f)) for f in sorted(CACHE.rglob('*.npz'))]
    write('CACHE_FILES',manifest)
    env=machine();dump(OUT/'ENVIRONMENT.json',env)
    for f in (OUT/'figures').glob('*.pdf'):
        assert f.with_suffix('.png').stat().st_size and f.read_bytes().startswith(b'%PDF')
    original=hashlib.sha256(subprocess.check_output(['git','diff','--binary','HEAD','--','.',':(exclude)baseline/stpq/p8_system',':(exclude)V100/stpq/p8_system'],cwd=ROOT)).hexdigest()
    if RUN=='run_20261226_01':assert original=='1415e3ba5d70aa119cce7da1916f169c78f9ea630e3fb65fdf3678e9cbe3793a'
    t=read(OUT/'COUNTS.json')
    gates=dict(absolute=t['absolute']==15,migration=t['migration']==15,stable=t['stable']==15,
       space=t['space_query']>=4 and t['Bmax']==15,rebuild=t['rebuild']>=72,joint=t['joint']>=72,complete=t['complete']>=34,
       build=t['build110']==7)
    auxerr=sum(bool(r.get('error')) for r in rows('AUX_GRID'))
    issues=[r for r in rows('DEDUP_TARGETS') if r['comparable']!='True']
    stamps={str(f.relative_to(OUT)):sha(f) for f in sorted(OUT.rglob('*')) if f.is_file() and 'slots' not in f.parts and f.suffix not in ['.log','.sha256'] and f.name!='AUDIT.json'}
    dump(OUT/'AUDIT.json',dict(execution='PASS' if not auxerr else 'CORE_PASS_AUX_PARTIAL',aux_failed=auxerr,
       qualification={k:'PASS' if v else 'FAIL' for k,v in gates.items()},counts=t,dedup_unpaired_rows=len(issues),
       base_commit=e['parent'],source=source,original_diff=original,files=stamps,device_checks=per,measurements=total,worker_elapsed_hours=sum(x["elapsed_s"] for x in duration)/3600,
       selector_time=s['time'],registration_time=e['time'],inputs_before_test=True,
       shadow_comparison=historical_flag(),limitations=['No full P7.6 oracle','Only 5 time blocks','Q curve historical, paired timings fresh',
       'Process peak is sampled, query scratch Torch-only','Repeated deterministic states are not independent partitions',
       'Sequential LAION incremental split has test-observed tuning','External appendix is not paired']))
    print(t,total,gates)
if __name__=='__main__':main()
