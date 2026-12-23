from .aggregate import *
import gzip,ast
def main():
    lk=locked()
    assert sha(OUT/'PROTOCOL.md')==lk['protocol']
    assert sha(OLD_CACHE/'native.so')==lk['native']
    assert not read(OUT/'RELEASE.json')['remaining']
    assert sha(CACHE/'protected.json')==lk['protected']
    protected=read(CACHE/'protected.json')
    changed=[k for k,v in protected.items() if not Path(k).is_file() or sha(k)!=v]
    assert not changed,changed[:5]
    assert subprocess.check_output(['git','status','--short','-uno'],text=True)==lk['tracked']
    assert subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()==lk['head']
    w,build,rat,qps,qr,quality,mem,stages,timeline=aggregate()
    assert len(quality)==126 and len(qps)==27 and len(qr)==18
    assert len(rows(OUT/'QUERY_RAW.csv'))==270
    assert len(rows(OUT/'SELECTION_RAW.csv'))==180
    assert len(timeline)==8
    assert sha(OUT/'PILOT.json')==locked('WIDTH_LOCK')['pilot']
    assert sha(CACHE/'encoder.so')==locked('WIDTH_LOCK')['binary']
    assert all(sha(CODE/k)==h for k,h in locked('WINNER')['sources'].items()
               if k in ['bench.py','selection.py','formal.py','decide.py','optional.py','online.py','verify.py','trace.py'])
    assert (OUT/'DEEP256/fixtures.done').exists() and (OUT/'GIST/ties.done').exists()
    assert read(OUT/'REGRESSION_VECTORS.json')['synthetic'] and read(OUT/'REDUCTION_REPLAY.json')['matching_fields']
    assert len(mem)==len(build)-10
    assert len(set(read(OUT/d/'DEVICE.json')['uuid'] for d in DATASETS))==5
    counts={}
    for root in (OUT/d for d in DATASETS):
        d=root.name
        assert all((root/(phase+'.done')).exists() for phase in ['selection','formal','verify','optional','online'])
        if d!='GIST':
            assert (root/'timeline.done').exists()
            assert {r['method'] for r in timeline if r['dataset']==d}=={'V0',w}
        ordered=[(tc,r,v,trial,direction) for tc,r,_ in POINTS[d][:-1] for trial in range(5)
                 for direction in [1,-1] for v in ['V0','V1',w][::direction]]
        assert [(r['top_c'],r['R'],r['version'],r['round'],r['direction']) for r in read(root/'ONLINE.json')]==ordered
        assert sha(root/'SELECTION.json')==locked('WINNER')['selection'][d]
        inputs=lk['inputs'][d]
        assert all(sha(p)==v for p,v in inputs['files'].items())
        a=np.load(root/'PAIRED.npz')
        check=read(root/'CHECKS.json')
        q=rows(root/'QUALITY.csv')
        for v in VERS+['PT41']:
            assert check[v]['exact']
            assert sum(check[v]['inventory'].values())==inputs['resident']
            sub=[r for r in q if r['version']==v]
            for j,r in enumerate(sub):
                assert np.isfinite(float(r['rmse']))
                assert int(r['hits'])==int(r['archive_hits'])==int(a[v][j,:,0].sum())
                assert abs(float(r['rmse'])-float(r['archive_rmse']))<1e-10
                assert (a[v][j,:,0]<=a[v][j,:,1]).all()
                if v in POOL+['V41']:
                    assert check[v]['repeat_comparison']
                    t=next(x for x in q if x['version']==('PT41' if v=='V41' else 'V1') and x['top_c']==r['top_c'])
                    assert all(t[k]==r[k] for k in ['id_sha','candidate_sha','rmse'])
                if v==w:assert r['quality']!='FAIL' and r['v1_lost']=='0'
        formal=read(root/'FORMAL.json')
        assert min(x['ts'] for x in formal)>locked('WINNER')['time']
        assert all(x['status']=='PASS' and x['seconds']>0 and np.isfinite(x['seconds']) for x in formal)
        assert all(r['resident_bytes']==inputs['resident'] for r in formal if r['version']!='cuVS')
        native={window:{r['resident_bytes'] for r in formal if r['version']=='cuVS' and r['window']==window}
                for window in ('A','B','C','D0')}
        assert native['A']==native['D0'] and native['B']==native['C']
        assert all(len(x)==1 for x in native.values())
        extra=2000*sum(DIMS[d])*4
        assert min(native['A'])-min(native['C'])==extra
        for window in 'ABC':
            record=next(x for x in read(root/('PROFILE_'+window+'.json')) if x['version']=='cuVS')
            buffers=[buf for buf in record['inventory'] if buf['kind']=='index']
            assert len(set(buf['pointer'] for buf in buffers))==len(buffers)
            assert sum(buf['bytes'] for buf in buffers if buf['name']=='extra_rotated_centers')==(extra if window=='A' else 0)
            assert record['resident_bytes'] in native[window]
        assert all(r['zero_rows']==(10 if d=='GIST' else 0) for r in formal)
        for window in ('A','B'):
            assert len({r['ids_sha256'] for r in formal if r['version'] in ['V1']+POOL and r['window']==window})==1
        counts[d]=dict(formal=len(formal),points=len(q),primary_pass=check[w]['quality'],resident=inputs['resident'],uuid=read(root/'DEVICE.json')['uuid'])
    assert all(sha(CODE/k)==v for k,v in locked('WIDTH_LOCK')['source'].items())
    for p in CODE.glob('*.py'):ast.parse(p.read_text())
    for p in (OUT/'logs').glob('*.log'):
        z=p.with_suffix('.log.gz')
        if not z.exists():z.write_bytes(gzip.compress(p.read_bytes(),mtime=0))
        assert gzip.decompress(z.read_bytes())==p.read_bytes()
        p.rename(CACHE/p.name)
    from PIL import Image
    for k in ['ABLATION','BUILD','REGRESSION','HOTSPOTS']:
        Image.open(OUT/(k+'.png')).verify()
        assert (OUT/(k+'.pdf')).read_bytes().startswith(b'%PDF')
    files={str(p.relative_to(OUT)):sha(p) for p in sorted(OUT.rglob('*')) if p.is_file() and p!=OUT/'AUDIT.json'}
    dump(OUT/'AUDIT.json',dict(start=lk['start'],end=time.time(),execution='PASS',frozen_source=lk['head'],recommendation=w,
        counts=counts,quality_points=len(quality),query_slots=270,selection_trials=150,build_trials=sum(v['formal']*5//6 for v in counts.values()),
        trace_count=len(timeline),files=files,code={p.name:sha(p) for p in CODE.iterdir() if p.is_file()},
        changes_to_frozen_files=changed,protected_files=len(protected),tracked_preserved=True,free=shutil.disk_usage(ROOT).free,
        protocol_adjustments=['RMS only. Use reciprocal multiplication as in MeanOps after pilot disagreement. Pilot division retained.',
            'Only profiler child initializes a CUDA context. The parent checks UUID and exclusivity.',
            '11-row 768D ATen reduction order differs from production. See ROW_COUNT_DIAGNOSTIC and REDUCTION_REPLAY. No encoder change.',
            'Primary CF precision and query budgets unchanged.'],
        statuses=rows(OUT/'ACCEPTANCE.csv'),failure_logs=[k for k in files if k.endswith(('.error.json','.failure.json'))]))
if __name__=='__main__':main()
