"""Validate recorded outputs and the original working tree, without using the GPU."""
from .common import *
import shutil
def main():
 pre=read(OUT/'PREFLIGHT.json');lock=read(OUT/'EXPERIMENT_LOCK.json')
 assert sha(OUT/'EXPERIMENT_LOCK.json')==(OUT/'EXPERIMENT_LOCK.sha256').read_text().strip()
 assert all(sha(p)==v for p,v in read(OUT/'MEASUREMENT_SOURCE_LOCK.json')['sha256'].items())
 assert sha(CACHE/'native.so')==read(OUT/'BUILD_BINARY.json')['sha256']
 changes=[p for p,h in pre['protected'].items() if not Path(p).exists() or sha(p)!=h]
 assert not changes,changes[:10]
 current=subprocess.check_output(['git','status','--short','--untracked-files=no'],text=True)
 assert ''.join(i for i in current.splitlines(True) if 'p6_build_profile/' not in i)==pre['status_start']
 assert len(list(OUT.glob('*/*NSYS_DONE.json')))==6
 for p in OUT.glob('*/*NSYS_DONE.json'):
  trace=read(p);assert sha(trace['report'])==trace['report_sha256']
 logs={};files=[]
 for ds in DATASETS:
  root=OUT/ds;i=read(root/'INPUT_AUDIT.json');f=lock['inputs'][ds]
  assert i['partition_sha']==sha(f['partition'])==f['partition_sha256'] and i['pca_sha']==sha(f['pca'])==f['pca_sha256']
  assert i['base_hash']==f['base_hash'] and i['shape']==[f['meta']['n'],sum(DIMS[ds])]
  v=read(root/'EXTRA_AUDIT.json')
  assert v['audit']['equivalent_unchanged_path']
  assert v['status']=='PASS' or (ds=='GIST' and v['native_fresh_replay']['same_vectors'])
  logs[ds]=dict(inputs=i,formal=read(root/'ENVIRONMENT_formal.json'),postcheck=v['status'],norm_error=v['norm_max_abs_error'],norm_diagnostic='PASS' if v['norm_max_abs_error']<1e-4 else 'FAIL',profile_count=len(read(root/'PROFILE_STAGES.json')),formal_end=read(root/'FORMAL_COMPLETE.json')['finished'])
  for p in root.glob('*.json'):files.append(p)
 assert read(OUT/'GIST/RECOVERY.json')['records']==12
 assert read(OUT/'LAION_S100/NORMALIZATION.json')['fully_replayed']
 r=read(OUT/'GIST/FRESH_COMPARISONS.json')
 assert len(r)==12 and all(d['same_vectors'] for a in r for d in a['diffs'])
 with (OUT/'RAW_TIMINGS.csv').open() as f:raw=list(csv.DictReader(f))
 assert sum(int(r['trial'])>=0 for r in raw)==150 and len(raw)==180
 for name in ('BUILD_TIMES','ENCODING_BREAKDOWN','HOTSPOTS'):
  for ext in ['.png','.pdf']:assert (OUT/(name+ext)).stat().st_size>5000
 external=['baseline/stpq/'+p for p in ['fixed_cuvs_partition/bridge.cu','fixed_cuvs_partition/native.py','p3_template_tradeoff/data.py','equal_bit_p06/codec.py','equal_bit_offline/quantization.py','p4_mode_a/prepare_data.py','p1_method_validation/api.py','p4_mode_a/api.py']]
 external+=[p for p in read(OUT/'BUILD_COMMAND.json')['command'] if p.endswith('.cu')]
 dump(OUT/'AUDIT.json',dict(start=lock['git_start'],time=time.time(),protected=len(pre['protected']),changed=changes,original_staged=pre['staged_start'],initial_status=pre['status_start'],original_status_preserved=True,lock_sha=sha(OUT/'EXPERIMENT_LOCK.json'),sources={str(p):sha(p) for p in list(CODE.glob('*.py'))+list(CODE.glob('*.cu'))+[Path(p) for p in external]},records={str(p.relative_to(OUT)):sha(p) for p in files+list(OUT.glob('*.csv'))+list(OUT.glob('*.png'))+list(OUT.glob('*.pdf'))+[OUT/'REPORT.md']},datasets=logs,execution='COMPLETE_WITH_LIMITATIONS',formal=150,warmup=30,nsys=6,profile=30,excluded='10 initial GIST B measurements excluded after warm-up failure. Full replacement in REPAIRED_B.json. Memory uses isolated GIST diagnostic only.',limitations=['A fused writes / output allocation asymmetry','GIST native C strict ID replay FAIL at duplicate-vector cutoff, vector equivalence PASS','LAION frozen P4 source normalized in FP16 then stored in FP32. Supplemental 1e-4 check FAIL','C fresh labels not deterministic. Native fit and predict not independently exposed','Transient sharing between device checks cannot be excluded'],disk_free=shutil.disk_usage(ROOT).free,release=read(OUT/'GPU_RELEASE.json')))
 print('protected',len(pre['protected']),'unchanged; accepted',len(raw),'including warm-up')
if __name__=='__main__':main()
