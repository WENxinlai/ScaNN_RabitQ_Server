"""Validate and summarize completed offline checkpoints, without rerunning GPUs."""
import json, csv, hashlib
from pathlib import Path
from decoupled_feasibility import ROOT,DIMS,RS,TCS,report,dump,csv_write

p=ROOT/'V100/stpq/decoupled_feasibility'
report(p)
rows=list(csv.DictReader((p/'ALL_POINTS.csv').open()))
# Use JSON numeric types for all independent checks.
rows=[]
for ds in DIMS:
 for f in sorted((p/ds).glob('*_d*.json')):rows+=json.loads(f.read_text())
audit={};closest=[];selected=[]
source_hash=hashlib.sha256((ROOT/'baseline/stpq/decoupled_feasibility.py').read_bytes()).hexdigest()
for ds,dims in DIMS.items():
 a=[r for r in rows if r['dataset']==ds];expected=2*len(dims)*len(TCS)*len(RS)*3
 assert len(a)==expected,(ds,len(a),expected)
 keys=[(r['projection'],r['D_head'],r['top_c'],r['R'],r['local_k']) for r in a]
 assert len(set(keys))==expected
 assert json.loads((p/ds/'PROGRESS.json').read_text())['status']=='complete'
 manifest=json.loads((p/ds/'MANIFEST.json').read_text());assert manifest['source_sha256']==source_hash
 for r in a:
  assert 0<=r['final_recall']<=r['stage1_recall_at10_R']+1e-12<=r['route_coverage']+1e-12<=1+1e-12
  assert r['fp16_rerank_recall']<=r['stage1_recall_at10_R']+1e-12
  assert abs(r['baseline_recall']-r['final_recall']-r['delta_recall'])<1e-12
  assert r['eligible']==(r['delta_recall']<=.003+1e-12 and r['dimension_speedup']>=2)
  assert r['valid_candidates_min']==r['R'] and r['valid_neighbors_min']==10
 # Baseline is independent of projection, Dhead, R and local writeback cap.
 for tc in TCS:assert len({r['baseline_recall'] for r in a if r['top_c']==tc})==1
 phase0=list(csv.DictReader((ROOT/f'V100/stpq/phase0_feasibility/{ds}/ALL_POINTS.csv').open()))
 differences={}
 for tc in TCS:
  previous=next(float(r['baseline_recall']) for r in phase0 if r['mode']=='local_topk' and r['batch']=='10000' and r['top_c']==str(tc))
  current=next(r['baseline_recall'] for r in a if r['top_c']==tc)
  differences[str(tc)]=current-previous
  if abs(current-previous)>1e-12:
   check=json.loads((p/'BASELINE_SHAPE_AUDIT.json').read_text())['by_top_c'][str(tc)]
   assert ds=='LAION' and abs(check['old_recall']-previous)<1e-12 and abs(check['new_recall']-current)<1e-12
 for projection in ['residual','original']:
  for mode in ['global_exact','local_16','local_32']:
   group=[r for r in a if r['projection']==projection and r['candidate_mode']==mode]
   closest.append(min(group,key=lambda r:(r['delta_recall'],-r['dimension_speedup'],r['R'])))
 ok=[r for r in a if r['eligible']]
 if ok:selected.append(max(ok,key=lambda r:(r['dimension_speedup'],r['index_compression_ratio'],-r['R'],r['final_recall'])))
 audit[ds]=dict(rows=len(a),expected=expected,quality_pass=sum(r['quality_pass'] for r in a),eligible=len(ok),baseline_delta_from_phase0=differences)
queue=json.loads((p/'QUEUE.json').read_text())
assert queue['status']=='complete' and queue['production_unchanged']
audit['total_rows']=len(rows);audit['source_sha256']=source_hash;audit['production_unchanged']=True
# Monotonic shortlist coverage as R grows, within each fixed configuration.
for r in rows:
 for s in rows:
  if all(r[k]==s[k] for k in ['dataset','projection','D_head','top_c','local_k']) and r['R']<s['R']:
   assert r['stage1_recall_at10_R']<=s['stage1_recall_at10_R']+1e-12
csv_write(p/'CLOSEST_CONFIGS.csv',closest);csv_write(p/'BEST_PER_DATASET.csv',selected)
dump(p/'FINAL_AUDIT.json',audit)
lines=['# 解耦两阶段：完成结果与误差定位','','SIFT 216、T2I 288、LAION 288，共792配置全部完成。候选集和全维FP16评测口径沿用上一轮；本轮改变表示和粗排/精排方式。分块舍入差异见文末审计。','','## 指定门槛下的最佳配置','','门槛：delta Recall≤0.3个百分点，且原生D/Dhead≥2。']
for ds in DIMS:
 matches=[r for r in selected if r['dataset']==ds]
 lines.append(f"- {ds}："+(str(matches[0]) if matches else '无达标配置。'))
lines+=['','## 各投影最接近质量门槛的配置（不截断每簇候选）','','以下按最小delta选择，均在原始网格内；数值为百分数，delta为百分点。Stage1覆盖率按全库精确GT，原FP16精排使用同一粗排Top-R。','','|数据集|投影|Dhead / R / top_c|FP16基线|Stage1覆盖|同Top-R原FP16精排|分组4bit最终|下降百分点|D/Dhead|payload / 索引压缩比|','|---|---|---|---:|---:|---:|---:|---:|---:|---|']
for r in closest:
 if r['candidate_mode']!='global_exact':continue
 lines.append(f"|{r['dataset']}|{r['projection']}|{r['D_head']} / {r['R']} / {r['top_c']}|{100*r['baseline_recall']:.3f}|{100*r['stage1_recall_at10_R']:.3f}|{100*r['fp16_rerank_recall']:.3f}|{100*r['final_recall']:.3f}|{100*r['delta_recall']:.3f}|{r['dimension_speedup']:.2f}|{r['payload_compression_ratio']:.2f} / {r['index_compression_ratio']:.2f}|")
lines+=['','## 每簇限额对照','','固定每个数据集不截断模式下最小delta的同一投影、Dhead、R、top_c，对比local16/32。','','|数据集|投影/Dhead/R/top_c|写回模式|Stage1覆盖%|最终Recall%|delta百分点|平均候选占比%|平均尾部/粗排算术量%|','|---|---|---|---:|---:|---:|---:|---:|']
for ds in DIMS:
 r=min([r for r in rows if r['dataset']==ds and r['candidate_mode']=='global_exact'],key=lambda r:r['delta_recall'])
 for mode in ['global_exact','local_16','local_32']:
  s=next(s for s in rows if all(s[k]==r[k] for k in ['dataset','projection','D_head','R','top_c']) and s['candidate_mode']==mode)
  lines.append(f"|{ds}|{s['projection']}/{s['D_head']}/{s['R']}/{s['top_c']}|{mode}|{100*s['stage1_recall_at10_R']:.3f}|{100*s['final_recall']:.3f}|{100*s['delta_recall']:.3f}|{100*s['candidate_fraction_mean']:.3f}|{100*s['tail_flops_over_head_mean']:.3f}|")
lines+=['','## 解释与边界','','- Stage1候选覆盖是该粗排候选集能达到的GT召回上限。原FP16精排对照进一步反映在该候选集上恢复原表示后的结果；最终结果与它的差距反映本轮旋转/FP16舍入/尾部量化的综合排序影响。','- 全局Top-R消除了32-query候选并集，但需要粗排先把正确邻居纳入Top-R；后续精排无法找回未入选的样本。','- local16/32属于额外有损截断。global_exact每簇保留128条足以得到R≤128的精确粗排全局Top-R；同分按较小ID优先。','- D/Dhead只是粗排维度模型。额外尾部算术比例假定重用粗排Head分数；离线脚本为了验证完整分数直接重新点积，未测优化实现的速度。候选占比和算术量小也不能推出访存、选择与精排实际时间低于5%。','- 压缩格式估算为Head FP16＋分组补齐的4bit槽＋FP16 scales，另列FP32旋转矩阵和共同中心/ID/offset。离线解码张量不代表部署存储；本轮没有实现打包CUDA解码。','- 原/残差PCA均为base-only未中心化二阶矩旋转；高维数据上的结果仅对应当前Dhead/R网格与固定分区。','- SIFT/T2I及LAION top_c32/48的FP16基线与Phase0一致；LAION top_c64差一个GT命中（0.001个百分点），已通过相同候选、不同矩阵分块形状的独立诊断复现，详见BASELINE_SHAPE_AUDIT.json。本轮delta全部采用本轮共同基线。四项CPU测试、小规模CPU/GPU ID对照、全网格唯一性/候选覆盖上界/Recall公式/R单调性检查通过。','','代码与协议：`baseline/stpq/decoupled_feasibility.py`、`DECOUPLED_PROTOCOL.md`；所有792条记录：`ALL_POINTS.csv`；各投影/模式最近门槛配置：`CLOSEST_CONFIGS.csv`。生产代码保持不变，不进入CUDA实施阶段。']
(p/'INTERPRETATION.md').write_text('\n'.join(lines)+'\n')
print(json.dumps(audit,indent=2))
