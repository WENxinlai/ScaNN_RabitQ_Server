from .common import *
import shutil
def main():
 OUT.mkdir(parents=True,exist_ok=True);CACHE.mkdir(parents=True,exist_ok=True)
 assert not (OUT/'EXPERIMENT_LOCK.json').exists()
 head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
 assert head=='dd8f54e6ca6f401a5dcc879fc7ca6018e91c3c8f'
 inputs=read(P6/'EXPERIMENT_LOCK.json')['inputs'];sources=[]
 for ds,i in inputs.items():
  old=ds in ('GIST','COHERE');i['mode']=2 if ds=='GIST' else 0
  i['backend']='production_a' if old else 'packed'
  root=P2/ds if old else P4/ds
  if old:
   qdir=ROOT/'.cache/e2e_final'/('stage2_text' if ds=='COHERE' else 'stage2_local')/'input'/ds
   i.update(query=str(qdir/'query.npy'),gt=str(qdir/'gt.npy'),pairs=str(ROOT/'.cache/stpq/pure_quant_comparison'/ds/'pairs.npz'))
   ref=read(ROOT/'V100/stpq/fixed_cuvs_partition_ablation/partition'/ds/'RESULT.json')['input_manifest']
   i['query_hash']=ref['query_sha256'];i['gt_hash']=ref['gt_sha256']
   assert sha(i['pairs'])==read(ROOT/'V100/stpq/pure_quant_comparison/ground_truth'/ds/'RESULT.json')['pairs_file_sha']
   archive=root/'RESULTS.csv';pair=root/'final_pair/SUMMARY.csv';name='A1'
  else:
   ref=read(root/'DATA_AUDIT.json')['hashes'];dd=Path(i['partition']).parent
   i.update(gt=str(dd/'gt.npz'),query_hash=ref['query'],split=str(dd/'split_ids.npz'))
   if ds!='DBPEDIA':i['query']=str(dd/'query.npy')
   assert sha(i['gt'])==ref['gt_file'] and sha(i['split'])==ref['split_ids']
   archive=root/'CURVE_RESULTS.csv';pair=root/'PAIRED_TARGET_COMPARISON.csv'
   name='A950' if ds=='LAION_S100' else 'A_'+'_'.join(map(str,DIMS[ds]))
  sources.extend([archive,pair,root/('final_pair/RAW.json' if old else 'paired/RAW.json')])
  i['points']=[]
  for tc,r,target in POINTS[ds]:
   def same(a):return a['config_id']==name and int(a['top_c'])==tc and int(a['R'])==r
   z=next(a for a in rows(archive) if same(a))
   assert int(z['mode'])==i['mode']
   recall=float(z['recall'])
   if target:
    match=next(a for a in rows(pair) if (a['name']=='baseline' if old else same(a) and float(a['target'])==target))
    assert abs(float(match['recall'])-recall)<1e-9 and recall>=target
   i['points'].append(dict(tc=tc,r=r,lk=int(z['local_k']),target=target,archive_recall=recall,source=str(pair if target else archive)))
   i['resident']=int(z['resident_bytes']);i['rmse']=float(z['neighbor_rmse'])
  i['files']={i[k]:sha(i[k]) for k in ['query','gt','split','pairs','partition','pca'] if k in i}
  assert sha(i['partition'])==i['partition_sha256'] and sha(i['pca'])==i['pca_sha256']
 protected=read(P6/'PREFLIGHT.json')['protected']
 for d in [P6,ROOT/'baseline/stpq/p6_build_profile',ROOT/'baseline/stpq/p4_mode_a',ROOT/'baseline/stpq/p1_method_validation',ROOT/'baseline/stpq/p3_template_tradeoff',ROOT/'baseline/stpq/equal_bit_p06']:
  sources.extend(f for f in d.rglob('*') if f.is_file() and '__pycache__' not in f.parts)
 protected.update({str(p):sha(p) for p in sources})
 dump(CACHE/'protected.json',protected)
 protocol="""# P6-3A v3 — frozen quality-only study

Approved by user. No search tuning or performance benchmark. Mode A, three nonempty segments. Native K=2000, P6 input, uncentered residual PCA, seed 100. Original IDs, complete queries and archived Top10. All true Top100 pairs use P1/P4 offline arithmetic, including rounded beta_head plus beta_delta even for GIST. Report the GIST stored beta_total estimator separately. Query uses GIST mode 2 (total and query correction), others mode 0. No original database rerank.

Grid, exact order and working points are in EXPERIMENT_LOCK.json. First check unchanged P3 materialize vs isolated G41/P00 and P6 A hashes of the centers, labels, PCA and 32-query IDs on the same inputs, plus original query Top-R and Top10. Require exact archive main hits. No timing or cost prediction. Report each pressure point separately. 108 specifications per dataset, 540 rows and 1512 full-batch operating points. No retuning.

FP32 projection and quantizer input. Baseline maximum and code generation FP32. Half-integer decoded coordinate u−(2^b−1)/2. Compute floor(x/delta)+2^(b-1), clamp, first maximum squared cosine numerator over code norm, then LS. Zero delta uses divisor one. Code norm cannot vanish. Nonzero RMS thresholds are not clipped. G41/G3/G5 use original rho order. CF evaluates coarse winners then valid ±1,±2 of the frozen coarse winner, resolving ties by original index. S uses the selection accumulation dtype and T is cast to FP32 for candidate generation. P10/P11 score, reduce and fit in FP32. P01/P11 use FP32 cross terms, reductions and bias differences. Preserve sequential subtraction and rounding to FP16 before delta, FP32 stored scales. All caches are process-local per frozen input, rotation and segment. No persisted indexes.

Strict and relaxed point limits are 0.02 and 0.05 pp plus absolute targets and storage/layout/finite gates. Resample paired query hit differences 2000 times via their empirical multinomial distribution, seed 100, two-sided percentile 95%. CI flags independent of point labels. Rank strict first by summed worst counts, P11 preference, worst loss, worst relative RMSE increase and lock label order. Exclude pressure from all decisions. LODO trains on four datasets by the same rule. GIST exact duplicate diagnostic accepts identical boundary vectors up to unmatched slots only. All results are exploratory.
"""
 (OUT/'PROTOCOL.md').write_text(protocol)
 files={str(p):sha(p) for p in CODE.glob('*.py')}
 obj=dict(start=time.time(),head=head,inputs=inputs,dims=DIMS,labels=[M,F,PREC],rho=RHO,grid=GRIDS,rms=RMS,CF_neighbors=[-2,-1,1,2],counts=COUNT,code=files,protocol=sha(OUT/'PROTOCOL.md'),protected=sha(CACHE/'protected.json'),points=1512,specs=540,seed=100,bootstrap=2000,threshold_pp=[.02,.05],free=shutil.disk_usage(ROOT).free,tracked=subprocess.check_output(['git','status','--short','-uno'],text=True))
 dump(OUT/'EXPERIMENT_LOCK.json',obj)
 (OUT/'EXPERIMENT_LOCK.sha256').write_text(sha(OUT/'EXPERIMENT_LOCK.json')+'\n')
if __name__=='__main__':main()
