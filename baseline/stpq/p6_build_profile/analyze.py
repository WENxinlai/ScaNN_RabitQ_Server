"""Only use accepted, paired wall-clock samples. Keep diagnostics separate."""
from .common import *
M=['STPQ','cuVS individual']
L=read(OUT/'EXPERIMENT_LOCK.json')
def group(name):
 for key,label in [('search_4','4-bit search'),('search_8','8-bit search'),('pack_','Packing'),('bias_','Bias'),('beta_','Bias'),('scale_','LS scales'),('full_residual','Residual'),('fused_pca','Projection'),('pca_','PCA fit'),('rotation_','QR + merge'),('native_partition','Partition')]:
  if name.startswith(key):return label
 return 'Other'
def run():
 raw=[];summary=[];stages=[];profile=[];mem=[];amd=[];breakdown=[];checks={}
 for ds in DATASETS:
  root=OUT/ds;inp=L['inputs'][ds];meta=inp['meta'];n=meta['n'];d=meta['d']
  rows=read(root/'RAW_TIMINGS.json')
  if ds=='GIST':
   rows=[r for r in rows if r['window']!='B']+read(root/'REPAIRED_B.json')
  assert len(rows)==36 and len({r['gpu_uuid'] for r in rows})==1
  diag=read(root/'PROFILE_STAGES.json')
  memory_run=read(root/'isolated/GIST/PROFILE_STAGES.json') if ds=='GIST' else diag
  assert len(diag)==6
  checks[ds]={}
  for w in 'ABC':
   pair=[];base=dict(dataset=ds,window=w)
   for m in M:
    q=sorted([r for r in rows if r['window']==w and r['method']==m],key=lambda r:r['trial'])
    assert [r['trial'] for r in q]==list(range(-1,5))
    assert all(r['status']=='PASS' and r['seconds']>0 and r['original_id_range'] and r['zero_rows']==n-meta['nonzero_n'] and r['order']==(M.index(m)+r['trial'])%2 for r in q)
    if w!='C' or m==M[0]:assert q[0]['equivalent_unchanged_path']
    assert len(set(r['resident_bytes'] for r in q))==1
    if w!='A' and m==M[1]:assert q[0]['resident_bytes']==meta['cap_bytes']
    checks[ds][w+' '+m]=dict(samples=len(q)-1,labels_hash_count=len(set(r['labels_sha'] for r in q)),top10_ordered_hash_count=len(set(r['ids_sha256'] for r in q)),warmup_reference=q[0]['equivalent_unchanged_path'])
    raw.extend({k:v for k,v in r.items() if k!='inventory'} for r in q)
    a=np.array([r['seconds'] for r in q[1:]]);pair.append(a)
    f=next(r for r in diag if r['method']==m and r['window']==w)
    assert f['gpu_uuid']==q[0]['gpu_uuid'] and f['audit']['status']=='PASS'
    total=f['seconds'];span=sum(s['gpu_event_s'] for s in f['stages'])
    row=dict(**base,method=m,wall_s=total,formal_s=np.median(a),instrument_diff_pct=100*(total/np.median(a)-1),event_sum_s=span,unattributed_s=total-span,**(f['partition_times'] or {}))
    profile.append(row)
    peak=next(r['memory'] for r in memory_run if r['window']==w and r['method']==m)
    mem.append(dict(**base,method=m,resident_MiB=q[0]['resident_bytes']/2**20,n_samples=len(peak['samples']),**{k:v for k,v in peak.items() if k!='samples'}))
    g={}
    for s in f['stages']:
     stages.append(dict(**base,method=m,**s,wall_share_pct=100*s['gpu_event_s']/total))
     key=group(s['stage']);g[key]=g.get(key,0)+s['gpu_event_s']
    if m==M[0]:
     breakdown.append(dict(**base,**g,Unassigned=total-span,wall_s=total))
     g['Both searches']=g['4-bit search']+g['8-bit search']
     for name,sec in g.items():
      frac=sec/total
      amd.append(dict(**base,phase=name,event_s=sec,share=frac,speed_2x=1/(1-frac/2),speed_5x=1/(1-.8*frac),limit=1/(1-frac)))
   ratio=pair[0]/pair[1]
   boot=np.median(np.random.default_rng(100).choice(ratio,(2000,5)),1)
   item=dict(**base,status='FUSED_STORE_AND_PREALLOCATION' if w=='A' else 'COMPARABLE',**{f'pair_{i}':v for i,v in enumerate(ratio)},paired_median=np.median(ratio),lo95=np.quantile(boot,.025),hi95=np.quantile(boot,.975))
   for k,v in zip(('stpq','cuvs'),pair):
    item.update({k+'_s':np.median(v),k+'_q1':np.quantile(v,.25),k+'_q3':np.quantile(v,.75),k+'_iqr':np.ptp(np.quantile(v,[.25,.75])),k+'_rows_s':n/np.median(v)})
   summary.append(item)
 for name,table in [('RAW_TIMINGS',raw),('SUMMARY',summary),('STAGES',stages),('PROFILE_CHECK',profile),('MEMORY',mem),('AMDAHL',amd),('BREAKDOWN',breakdown)]:
  csv_write(OUT/(name+'.csv'),table)
 dump(OUT/'CORRECTNESS.json',checks)
 for x in summary:print(x['dataset'],x['window'],*(round(x[k],3) for k in ('stpq_s','cuvs_s','paired_median')))
if __name__=='__main__':run()
