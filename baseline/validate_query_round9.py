"""Audit LAION large-batch prefetch evaluation and artifact provenance."""
import hashlib
import json
from pathlib import Path
import statistics as st
import subprocess
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'V100/query_optimization/20261011_prefetch'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
for name,digest in read(OUT/'CORRECTNESS_PROVENANCE.json')['source_sha256'].items():assert sha(ROOT/name)==digest,name
for name,count in [('CORRECTNESS',16),('MEMCHECK',16),('RACECHECK',7),('SYNCCHECK',7)]:
    v=read(OUT/f'{name}.json');assert v['status']=='passed' and v['count']==count
for name in ['MEMCHECK','SYNCCHECK']:assert 'ERROR SUMMARY: 0 errors' in (OUT/f'{name}.log').read_text()
assert 'RACECHECK SUMMARY: 0 hazards' in (OUT/'RACECHECK.log').read_text()
r=read(OUT/'LAION.json');assert r['status']=='complete' and r['same_index_as_p0']
assert r['index_fingerprints']==read(ROOT/'V100/query_optimization/20261008/LAION.json')['index_fingerprints']
assert r['ground_truth']==read(ROOT/'V100/query_optimization/20261008/LAION.json')['ground_truth']
for name,digest in r['source_sha256'].items():assert sha(ROOT/name)==digest,name
history=ROOT/r['history']['path'];assert sha(history)==r['history']['sha256']
hist=read(history)['methods']['cuda_cached_fused']['measurements']
budgets={v['top_c'] for v in hist if v['batch_size']==10000}
assert len(budgets)==44
assert all(v['batch_size']==10000 and not v['cached'] for v in r['full']+r['ablation'])
s=r['selections']['10000'];prev={v['top_c']:v for v in r['full'] if v['variant']==s['previous']}
refs={v['top_c']:v for v in r['full'] if v['variant']=='reference'}
for variant in {v['variant'] for v in r['full']}:
    rows=[v for v in r['full'] if v['variant']==variant]
    assert len(rows)==44 and {v['top_c'] for v in rows}==budgets
for row in r['full']+r['ablation']:
    expected=st.mean(row['preprocess_group_s'])+st.mean(row['pipeline_group_s'])
    assert abs(row['seconds']-expected)<1e-10 and abs(row['qps']-10000/expected)<1e-5
    assert row['recall_at_10']==refs[row['top_c']]['recall_at_10'] and row['invalid_ids']==row['duplicate_ids']==0
    if row['variant']!='reference':assert row['ids_equal'] and row['scores_equal']
assert len(r['ablation'])==9 and len(r['full'])==132
assert {v['top_c'] for v in r['ablation']}=={79,180,512}
assert {v['variant'] for v in r['full']}=={'reference','scan_v6_q32_alias','scan_v7_q32_prefetch'}
candidate=[v for v in r['full'] if v['variant']==s['tile_winner']]
accepted=s['tile_winner']!=s['previous'] and all(v['qps']>=prev[v['top_c']]['qps'] for v in candidate)
assert s['accepted']==accepted and s['final_variant']==(s['tile_winner'] if accepted else s['previous'])
final=[v for v in r['full'] if v['variant']==s['final_variant']]
assert all(v['qps']>=prev[v['top_c']]['qps'] and v['qps']>=refs[v['top_c']]['qps'] for v in final)
samples=[json.loads(line) for line in (OUT/'LAION.gpu.jsonl').read_text().splitlines()]
for sample in samples:
    for line in sample['processes'].splitlines():
        if line.startswith(r['gpu_uuid']+','):assert int(line.split(',')[1])==sample['pid'],line
assert all(d['variant']=='scan_v7_q32_prefetch' for d in r['diagnostics'])
for item in read(OUT/'PLOT_SOURCES.json').values():assert sha(ROOT/item['path'])==item['sha256']
prior={}
for name in ['integration_copy.py','baseline/query_kernels/ops.cu','baseline/query_kernels/tiles_v2.cu','baseline/query_kernels/selection_v3.cu','baseline/query_kernels/reuse_v4.cu','baseline/query_kernels/warp_v5.cu','baseline/query_kernels/layout_v6.cu']:
    data=(ROOT/name).read_bytes();assert data==subprocess.check_output(['git','show','5c1008d:'+name])
    prior[name]=sha(ROOT/name)
(OUT/'REFERENCE_PRESERVATION.json').write_text(json.dumps(dict(base_commit='5c1008d',unchanged=prior),indent=2)+'\n')
artifacts={p.name:sha(p) for p in OUT.iterdir() if p.suffix in ['.json','.jsonl','.log','.csv','.png','.cu'] and p.name!='VALIDATION.json'}
result=dict(status='passed',correctness_cases=16,memcheck_errors=0,racecheck_hazards=0,synccheck_errors=0,ablation_rows=9,full_rows=len(r['full']),budget_count=44,final=s['final_variant'],accepted=accepted,gpu_uuid=r['gpu_uuid'],gpu_samples=len(samples),other_gpu_processes_detected=False,source_hashes_match=True,outputs_equal=True,artifact_sha256=artifacts,note='Other baselines historical; GPU monitoring sampled; original and earlier kernels preserved.')
(OUT/'VALIDATION.json').write_text(json.dumps(result,indent=2)+'\n');print('PASS',s['final_variant'],'accepted',accepted)
