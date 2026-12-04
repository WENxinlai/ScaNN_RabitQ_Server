"""CPU-only completeness, provenance, numerical-result and policy audit."""
import csv,json,hashlib,ast
from pathlib import Path
import torch
from baseline.stpq.cuda_v2 import AdaptiveSearch

ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'V100/stpq/cuda_v2';HERE=ROOT/'baseline/stpq'

def run():
    raw=list(csv.DictReader((OUT/'ALL_RAW_POINTS.csv').open()))
    assert len(raw)==952
    assert len({tuple(r[k] for k in ('dataset','batch','method','top_c','direction')) for r in raw})==952
    ds_audits=[]
    for ds,expected in [('SIFT',476),('GIST',168),('LAION',308)]:
        rs=[r for r in raw if r['dataset']==ds];assert len(rs)==expected
        progress=json.loads((OUT/ds/'PROGRESS.json').read_text());assert progress['state']=='complete'
        quality=json.loads((OUT/ds/'QUALITY.json').read_text());assert quality['passed']
        assert len(quality['rows'])==(18 if ds=='SIFT' else 9)
        assert all(r['merge_exact'] and r['final_id_equal_fraction']==1 and r['recall']==r['torch_recall'] for r in quality['rows'])
        manifest=json.loads((OUT/ds/'MANIFEST.json').read_text())
        for n,sha in manifest['production_sha256'].items():assert hashlib.sha256((ROOT/n).read_bytes()).hexdigest()==sha
        for r in rs:
            t=sum(float(r[f'trial{i}_s']) for i in range(3))/3
            assert abs(t-float(r['time_s']))<1e-12 and abs(int(r['batch'])/t-float(r['qps']))<1e-5
        ds_audits.append(dict(dataset=ds,raw_points=len(rs),quality_cases=len(quality['rows']),production_unchanged=True))
    assert json.loads((OUT/'SMOKE_CORRECTNESS.json').read_text())['passed']
    assert json.loads((OUT/'GIST/FP16_TILING_AUDIT.json').read_text())['passed']
    assert json.loads((OUT/'LAION/PYTORCH_FULL_AUDIT.json').read_text())['passed']
    prepare=json.loads((OUT/'LAION/PREPARE.json').read_text())
    assert prepare['base_rows']==[0,990448] and prepare['query_rows']==[990448,1000448] and prepare['source_id_overlap']==0 and prepare['training_base_only']
    assert all(x['gt_overlap']==1 for x in prepare['fp64_gt_audit'])
    rc=json.loads((OUT/'RECHECK_COMPLETE.json').read_text());assert rc['complete'] and rc['points']==84
    policy=[]
    for d,e,t,want in [(128,.99,0,'fp16'),(512,.9,None,'fp16'),(512,.9,.95,'fp16'),(512,.95,.9,'decoupled')]:
        f={'vectors':torch.empty(0,d)};s=AdaptiveSearch(f,{},e,t)
        assert s.backend==want and ((s.fp16 is None)==(want=='decoupled')) and ((s.dec is None)==(want=='fp16'))
        policy.append(dict(D=d,head_energy=e,threshold=t,backend=s.backend))
    for bad in (-.1,1.1,float('nan')):
        try:AdaptiveSearch({'vectors':torch.empty(0,512)},{},.9,bad)
        except ValueError:pass
        else:raise AssertionError('invalid threshold accepted')
    sources={}
    for p in sorted(HERE.iterdir()):
        if p.suffix not in ('.py','.cu','.cpp','.md'):continue
        sources[str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest()
        if p.suffix=='.py':ast.parse(p.read_text())
    (OUT/'SOURCE_LOCK.json').write_text(json.dumps(dict(sources=sources,note='Formal kernel/query code unchanged during measurements. After timing, AdaptiveSearch gained range validation and releases its unused index reference; query numerical functions unchanged.'),indent=2))
    (OUT/'FINAL_AUDIT.json').write_text(json.dumps(dict(passed=True,datasets=ds_audits,raw_points=952,aggregate_points=476,recheck_points=84,laion_full_pytorch_queries=128,
        independent_gt_fp64_queries=8,smoke_cases=45,adaptive_policy=policy,independent_spectrum_calibration='not performed; threshold defaults to None',production_unchanged=True),indent=2))
    print('PASS final audit')

if __name__=='__main__':run()
