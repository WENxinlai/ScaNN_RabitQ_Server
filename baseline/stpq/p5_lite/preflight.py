"""Register metadata and source hashes without opening formal query/GT arrays."""
from .common import *
import subprocess, shutil
def records(obj):
 if isinstance(obj,dict):
  yield obj
  for v in obj.values():yield from records(v)
 elif isinstance(obj,list):
  for v in obj:yield from records(v)
def main():
 assert subprocess.check_output(['git','branch','--show-current'],text=True).strip()=='main'
 OUT.mkdir(parents=True,exist_ok=True);CACHE.mkdir(parents=True,exist_ok=True)
 assert not (OUT/'EXPERIMENT_LOCK.json').exists(),'Do not overwrite a prior run'
 inputs={};references={};sources={}
 from baseline.stpq.p4_mode_a.common import CONFIGS
 spectra=read(ROOT/'V100/stpq/p2a_validation/SPECTRA_ONLY.json')
 for ds in DATASETS:
  if ds in ['COHERE','GIST']:
   base=ROOT/'.cache/e2e_final'/('stage2_text/input' if ds=='COHERE' else 'stage2_local/input')/ds/'base.npy'
   part=ROOT/'.cache/stpq/fixed_cuvs_partition_ablation'/ds/'partition.npz';pca=ROOT/'.cache/stpq/equal_bit_offline'/ds/'pca.npz'
   ref=read(ROOT/'V100/stpq/fixed_cuvs_partition_ablation/partition'/ds/'RESULT.json')
   meta=dict(spectra[ds]);meta.pop('eigenvalues');meta['d']=768 if ds=='COHERE' else 960
   inp=dict(base=str(base),partition=str(part),pca=str(pca),base_hash=ref['input_manifest']['base_sha256'],centers_hash=ref['centers_sha'],labels_hash=ref['labels_sha'],meta=meta)
   cuts=set()
   roots=[ROOT/'V100/stpq/p1_method_validation',ROOT/'V100/stpq/p2_allocation_execution']
   for root in roots:
    for p in root.rglob('*.json'):
     if ds not in p.parts or not (p.name in ['QUALITY.json','ORACLE_RESULTS.json','REPRESENTATIONS.json']):continue
     if 'p2_3' in p.parts:continue
     try:obj=read(p)
     except (ValueError,OSError):continue
     for r in records(obj):
      if r.get('bits')==[16,8,4] and r.get('dims') and ('recall' in r or 'config_id' in r):cuts.add(tuple(r['dims']));sources[str(p)]=sha(p)
   cuts.update([(192,192,384),(160,288,320)] if ds=='COHERE' else [(160,448,352),(128,576,256)])
   references[ds]=[config(x) for x in sorted(cuts)]
  else:
   folder=(ROOT/'.cache/stpq/p4_mode_a/run_20261222_01/DBPEDIA') if ds=='DBPEDIA' else Path('/tmp/lwx_stpq_p4/run_20261222_01')/ds
   audit=read(P4/ds/'DATA_AUDIT.json');cap=read(P4/ds/'NATIVE_ERROR_REFERENCE.json')['resident_bytes']
   meta=dict(n=audit['n'],d=audit['d'],nonzero_n=audit['n']-audit['zero_base'],nclusters=2000,cap_bytes=cap)
   inp=dict(base=str(folder/('source_vectors.npy' if ds=='DBPEDIA' else 'base.npy')),partition=str(folder/'partition.npz'),pca=str(folder/'pca.npz'),base_hash=audit['hashes']['base'],meta=meta)
   if ds=='DBPEDIA':
    # Only the base ID member is accessed; query IDs and vectors are not loaded.
    with np.load(folder/'split_ids.npz') as z:ids=z['base']
    np.save(CACHE/'DBPEDIA_base_ids.npy',ids);inp['base_ids']=str(CACHE/'DBPEDIA_base_ids.npy');inp['base_ids_hash']=ah(ids)
   references[ds]=[c for c in CONFIGS[ds] if c['family']=='A']
   for p in [P4/ds/'DATA_AUDIT.json',P4/ds/'NATIVE_ERROR_REFERENCE.json']:sources[str(p)]=sha(p)
  inp['partition_sha256']=sha(inp['partition']);inp['pca_sha256']=sha(inp['pca']);inputs[ds]=inp
  a=np.load(inp['pca']);assert a['p'].shape==(meta['d'],meta['d']);assert np.isfinite(a['eigenvalues']).all()
 bounds={ds:len([1 for tc in TCS for r in RS[ds] if tc*LK[ds]>=r]) for ds in DATASETS}
 payload=dict(created=time.time(),git_start=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),inputs=inputs,references=references,reference_sources=sources,top_c=TCS,R=RS,local_k=LK,targets=TARGETS,cap_fractions=[1.,1.2],gamma=.990,samples=256,seed=100,calibration=dict(top_c=64,R=128,width_step=32,maximum_width=256,self_exclusion='before all top-k',reference='probe-only exact FP32 Top10',sample_sequence='PCG64 seed choice(size=512, replace=False), nested prefixes'),sensitivity=dict(samples=[128,512],gamma=[.995],seeds=[42,2026],budgets=[[32,64],[96,256]],cartesian=False),query_points_per_new_index=bounds,reference_config_counts={k:len(v) for k,v in references.items()},selector_file_policy='base, partition, PCA, base IDs and this lock only; no formal query/GT/quality/performance reads')
 dump(OUT/'EXPERIMENT_LOCK.json',payload);(OUT/'EXPERIMENT_LOCK.sha256').write_text(sha(OUT/'EXPERIMENT_LOCK.json')+'\n')
 dump(OUT/'SELECTOR_INPUTS.json',dict(inputs=inputs,gamma=.990,samples=256,seed=100,top_c=64,R=128,local_k=LK,cap_fractions=[1.,1.2],sample_sequence=payload['calibration']['sample_sequence']))
 (OUT/'SELECTOR_INPUTS.sha256').write_text(sha(OUT/'SELECTOR_INPUTS.json')+'\n')
 protected={}
 for root in ['baseline/stpq/tri_tier_v3','baseline/stpq/decoupled_sc_v3','baseline/stpq/p4_mode_a','baseline/stpq/p1_method_validation','baseline/stpq/p2_allocation_execution','V100/stpq/p4_mode_a/run_20261222_01']:
  for p in (ROOT/root).rglob('*'):
   if p.is_file() and '__pycache__' not in p.parts:protected[str(p)]=sha(p)
 for name in ['scann_indexing.py','gemini_quantize.py','integration_copy.py']:protected[str(ROOT/name)]=sha(ROOT/name)
 dump(OUT/'PREFLIGHT.json',dict(protected=protected,status_start=subprocess.check_output(['git','status','--short','--untracked-files=no'],text=True),staged_start=subprocess.check_output(['git','diff','--cached','--name-only'],text=True),disk={str(p):shutil.disk_usage(p)._asdict() for p in [ROOT,Path('/tmp')]},space_plan='No vector copies or persistent full indices; <=200 MiB new result/code and <=500 MiB temp compilation/calibration artifacts. Stop before exhausting reserve; no deletion.'))
 assert allocation(dict(n=990448,nonzero_n=990448,nclusters=2000,d=512),224,10**12)['dims']==[224,32,256]
 assert allocation(dict(n=999000,nonzero_n=999000,nclusters=2000,d=1536),192,10**12)['m_max']==960
 dump(OUT/'UNIT_TESTS.json',dict(integer_allocation='PASS',LAION_224=[224,32,256],LAION_bits=9.5,DBPEDIA_mmax=960,formal_queries_opened=False))
 print(json.dumps(dict(reference_counts=payload['reference_config_counts'],points_per_index=bounds),indent=2))
if __name__=='__main__':main()
