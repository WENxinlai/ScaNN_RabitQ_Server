from .common import *
def main():
    from PIL import Image
    info=locked();sel=locked('SELECTOR_LOCK')
    assert sha(OUT/'PROTOCOL.md')==info['protocol']
    assert sha(CACHE/'encoder.so')==info['binary']
    assert sha(OUT/'EXPERIMENT_LOCK.json')==sel['initial']
    assert sha(OUT/'FIRST_ROUND.csv')==sel['first']
    assert sha(OUT/'DEVICE_MODEL.json')==sel['profile']
    assert all(sha(CODE/k)==h for k,h in sel['code'].items())
    checks={};points=0;ret=0
    for ds in DATASETS:
        root=OUT/ds
        i=locked(ds+'/BASE');dev=read(root/'DEVICE.json')['uuid']
        assert all((root/(k+'.done')).exists() for k in ['probe','joint','diagnostics','formal','pair','build','verify','bias','calpair'])
        opened=read(root/'TEST_READ.json')
        assert opened['first']>sel['time'] and opened['selector']==sha(OUT/'SELECTOR_LOCK.json')
        assert opened['gt']==info['formal'][ds]['gt_hash'] and opened['query']==info['formal'][ds]['query_hash']
        retest=locked(ds+'/RETEST')
        assert retest['lock']==opened['selector']
        assert retest['time']<read(root/'PAIRED.json')['time']
        paired_keys=set()
        assert all(sha(i[k])==i[k+'_sha256'] for k in ['partition','pca'])
        assert i==info['inputs'][ds]
        v=read(root/'VALIDATION.json')
        g=set();expected={(tuple(s),t,r) for s in sel['reference'][ds] for t in TCS for r in RS[ds] if t*LK[ds]>=r}
        expected.update(((),t,0) for t in TCS)
        repeat=[];peaks=[]
        for path in [*sorted((root/'curve').glob('*.json')),root/'PAIRED.json']:
            a=read(path)
            assert a['uuid']==dev
            paired=path.name=='PAIRED.json'
            hits=np.load(CACHE/ds/(path.stem.lower()+'_hits.npz' if paired else path.stem+'_hits.npz'))['hits']
            assert ah(hits)==a['hits_hash']
            for h,x in zip(hits,a['points'],strict=True):
                k=(tuple(x['s']),x['C'],x['R'])
                assert len(h)==i['batch'] and np.max(h)<=10
                assert np.isclose(h.sum()/h.size/10,x['recall'])
                t=np.array(x['raw'])
                assert t.shape==(10,3) and np.isfinite(t).all() and t.min()>0
                assert np.isclose(i['batch']/np.median(t.mean(1)),x['qps'])
                peaks.append(x['torch_query_extra'])
                if not paired:g.add(k)
                else:
                    paired_keys.add(k)
                    ret+=1
                if 'repeat_hits' in x and len(set(x['repeat_hits']))>1:
                    y=x['repeat_hits']
                    repeat.append(dict(paired=paired,C=x['C'],hits=y,cross=[t for t in i['targets'] if min(y)<t*i['batch']*10<=max(y)]))
        assert paired_keys=={(tuple(s),tc,r) for s,tc,r in retest['points']} and paired_keys<=g
        assert g==expected,(ds,len(g),len(expected))
        points+=len(g)
        assert len(read(root/'BUILD.json'))==12
        assert all(t['uuid']==dev for t in read(root/'BUILD.json'))
        assert len(read(root/'CAL_PAIR.json'))==24
        fresh=read(root/'BUILD.json')
        assert {(t['budget'],t['trial']) for t in fresh}==set(itertools.product([100,120],range(6)))
        for t in fresh:
            by={x['way']:x for x in t['paths']}
            assert all(np.isfinite(x['seconds']) and x['seconds']>0 for x in t['paths'])
            assert by['cuVS']['ready'] and by['auto']['ready']==('manual' in by)
            if 'manual' in by:
                assert by['manual']['s']==by['auto']['s']
                assert by['manual']['resident']==by['auto']['resident']<=i['meta']['cap_bytes']*t['budget']//100
                if t['trial']:
                    sample=read(root/f"QA_{t['budget']}_{t['trial']}.json")
                    assert sorted(x['target'] for x in sample)==sorted(i['targets'])
                    assert all(0<=x['recall']<=1 for x in sample)
        check=read(root/'PROBE.json')
        legacy=read(P5/ds/'selection/SELECTION_LOCK.json')['decisions']
        assert len(check)==24
        match=all((z['picks'][k] or {}).get('dims')==(legacy[k]['selected'] or {}).get('dims') for z in check for k in ['100','120'])
        err=max([abs(t['diff_pp']) for t in v['points']]+[abs(t['delta_pp']) for t in check[3]['production']])
        checks[ds]=dict(uuid=dev,grid=len(g),formal_first_read=read(root/'TEST_READ.json')['first'],old_match=match,prod_max_abs_pp=err,prod_overlap_min=min(t['overlap'] for t in v['points']),route_pos_diff=sum(t['diff'] for t in v['ranks']),small_gt_diff=v['tiny_diff'],large_gt_set_diff=v['full_set_diff'],query_peak_extra=max(peaks),native_variations=repeat,failures=[x.name for x in (root/'curve').glob('*.failed*')],engineering_pass=match and err<=.05001 and not v['tiny_diff'] and not v['full_set_diff'])
    assert points==sel['points']
    assert len(table(OUT/'GRID.csv'))==points and len(table(OUT/'TARGETS.csv'))==150
    assert len(list((OUT/'figures').glob('*.png')))==7 and (OUT/'REPORT.md').stat().st_size>0
    assert len({x['uuid'] for x in checks.values()})==len(DATASETS)
    for x in table(OUT/'TARGETS.csv'):
        if x['method']!='cuVS' and x['s']:
            assert int(x['bytes'])<=info['inputs'][x['dataset']]['meta']['cap_bytes']*int(x['budget'])//100
        if x['status']=='PASS':
            assert float(x['recall'])>=float(x['target']) and float(x['ret_ratio'])>=.90
    for f in (OUT/'figures').glob('*.png'):
        Image.open(f).verify()
        assert f.with_suffix('.pdf').read_bytes().startswith(b'%PDF')
    gpu=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
    processes=subprocess.check_output(['ps','-eo','pid,args'],text=True)
    jobs=[x for x in processes.splitlines() if 'python -Bu -m baseline.stpq.p7_auto_split.' in x and not 'bash' in x]
    assert not jobs,jobs
    assert not subprocess.check_output(['git','diff',info['commit'],'--','baseline/stpq/p5_lite','baseline/stpq/p6_3bc_fused','baseline/stpq/tri_tier_v3','V100/stpq/p5_lite','V100/stpq/p6_3bc_fused','baseline/stpq/p4_mode_a','V100/stpq/p4_mode_a'])
    payload=dict(start=info['commit'],end=time.time(),selector_time=sel['time'],datasets=checks,curve_points=points,paired_points=ret,
        scope='P7 only',gpu_process_snapshot=gpu,own_jobs=jobs,totals=table(OUT/'TOTALS.csv'),known_limits=['Archived inputs and workload identifiers are routed by the outer driver only. The Python loader guard is not a kernel sandbox.','Empirical intervals are pointwise and unadjusted.','Top10 GT set equivalence and strict order are reported separately.','Fresh build quality is independent of frozen-partition testing.'],
        code={p.name:sha(p) for p in CODE.iterdir() if p.is_file()},cache={str(p):sha(p) for p in CACHE.glob('*/*') if p.suffix in ['.npz','.csv']},
        artifacts={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='AUDIT.json' and 'logs' not in p.parts})
    dump(OUT/'AUDIT.json',payload)
    print(points,ret,[(k,t['engineering_pass']) for k,t in checks.items()])
if __name__=='__main__':main()
