from .analyze import *
import shutil
def main():
    lk=lock()
    for k,v in lk['code'].items():
        if sha(k)!=v:
            assert Path(k).name=='worker.py' and ah(np.frombuffer(Path(k).read_bytes()+b'\n',dtype=np.uint8))==v
    assert sha(OUT/'PROTOCOL.md')==lk['protocol']
    assert sha(CACHE/'protected.json')==lk['protected']
    protected=read(CACHE/'protected.json')
    assert all(sha(p)==h for p,h in protected.items())
    status=subprocess.check_output(['git','status','--short','-uno'],text=True)
    assert status==lk['tracked']
    assert subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()==lk['head']
    points,betas,segs=gather()
    table=summarize(points,DATASETS)
    assert len(table)==108 and len(betas)==756 and len(segs)==120
    rec=read(OUT/'RECOMMENDED_SPEC.json')
    assert pick(table)==rec['simplest']
    assert sha(OUT/'RECOMMENDED_SPEC.json')==(OUT/'RECOMMENDED_SPEC.sha256').read_text().strip()
    tests=[]
    for p in points:
        assert all(np.isfinite(v) for v in p.values() if isinstance(v,float))
        assert 0<=p['recall']<=p['coverage']<=1
        assert all(0<=p[k]<=1 for k in ['overlap_R','overlap_10','changed_order','changed_mid','changed_far'])
        assert p['same']+p['worse']+p['improved']==p['queries']
        assert p['hits']+p['net_lost']==round(p['queries']*10*next(y['archive_recall'] for y in lk['inputs'][p['dataset']]['points'] if y['tc']==p['top_c']))
    for d in DATASETS:
        a=read(OUT/d/'AUDIT.json')
        assert a['baseline_verified'] and a['specs']==108 and a['start']>=lk['start']
        assert abs(a['b0_rmse']-lk['inputs'][d]['rmse'])<1e-10
        assert a['zeros']==(10 if d=='GIST' else 0)
        assert len(a['equal_tensors'])>=10
        for p,h in lk['inputs'][d]['files'].items():assert sha(p)==h
        tests.append(dict(dataset=d,uuid=a['uuid'],pid=a['pid'],start=a['start'],end=a['end'],points=a['points'],resident=sum(a['inventory'].values()),b0=True))
    assert len(set(x['uuid'] for x in tests))==5
    gpu=read(OUT/'GPU_RELEASE.json')
    assert not gpu['remaining_workers']
    for x in OUT.glob('*.png'):
        from PIL import Image
        Image.open(x).verify()
    manifest={str(f.relative_to(OUT)):sha(f) for f in sorted(OUT.rglob('*')) if f.is_file() and f!=OUT/'AUDIT.json' and f.suffix!='.log'}
    dump(OUT/'AUDIT.json',dict(execution='PASS',git_start=lk['head'],protected_files=len(protected),tracked_state_preserved=True,
        datasets=tests,segments=len(segs),specs=540,main_points=sum(p['target'] is not None for p in points),pressure_points=sum(p['target'] is None for p in points),
        paired_bias=len(betas),method_counts=dict(Counter(v['status'] for v in table)),recommended=rec['simplest'],
        quality_only=True,no_speed_claim=True,bootstrap=2000,files=manifest,code={p.name:sha(p) for p in CODE.glob('*') if p.is_file()},
        corrections=['One trailing blank line removed from worker.py after execution for git diff --check. Original locked SHA verified by appending one LF.', 'Synthetic zero-vector test initially expected winner ID 0 for M1. Corrected test to global grid index 40. No changes to locked encoder.'],
        free=shutil.disk_usage(ROOT).free,end=time.time()))
if __name__=='__main__':main()
