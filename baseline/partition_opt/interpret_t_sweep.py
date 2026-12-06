"""Generate decision tables from the completed W1 CSVs (no GPU measurement)."""
import csv
from pathlib import Path
from .t_sweep import analyze
# Rebuild the raw report before adding interpretation, so reruns are idempotent.
analyze()
O=Path('/home/lwx/V100/partition_opt/t_sweep')
def read(n):return list(csv.DictReader((O/n).open()))
s=read('SUMMARY.csv');q=read('QUALITY_SUMMARY.csv');t=read('TARGET_SCAN.csv');g=read('SIFT_GATES.csv')
lines=['## W1 结论与分区选型','',
'**本轮没有发现 CG3 精修在三个数据集上稳定胜过球面 KMeans。建议后续 W2 以球面 KMeans 为默认分区，保留 CG3 为各向异性目标的可选求解器。** 调低 GIST/LAION 的 T 改善了质量，但同搜索簇数下仍未全面超过球面分区。部分达标点的扫描量小幅减少，属于构建成本、质量余量与扫描量之间的权衡。',
'', '### 代表配置：同时看构建时间与同预算质量', '',
'以下展示全量训练 frac=1；SIFT/LAION 为10K query，GIST为1K。T选择按同预算质量最接近球面的实测配置展示：SIFT .1、LAION/GIST .05；LAION另列 .1 的达标扫描量权衡。全部16配置/数据集的原始值保留在CSV中；SIFT/LAION包含两个query规模，GIST为1K。', '',
'|数据集|配置|分区均值±标准差(s)|活跃峰值GiB|Recall@10 (top_c=32)|Recall@10 (48)|Recall@10 (64)|Recall@10 (96)|',
'|---|---|---:|---:|---:|---:|---:|---:|']
chosen={ 'SIFT':['spherical_f1','cg3_f1_t0.1'], 'LAION':['spherical_f1','cg3_f1_t0.05','cg3_f1_t0.1'], 'GIST':['spherical_f1','cg3_f1_t0.05','cg3_f1_t0.1']}
for ds,names in chosen.items():
 for n in names:
  a=next(r for r in s if (r['dataset'],r['name'])==(ds,n));batch=1000 if ds=='GIST' else 10000
  pp=sorted([r for r in q if (r['dataset'],r['name'],int(r['batch']))==(ds,n,batch)],key=lambda r:int(r['top_c']))
  lines.append(f"|{ds}|{n}|{float(a['time_mean']):.3f} ± {float(a['time_std']):.3f}|{float(a['peak_GiB']):.3f}|"+'|'.join(f"{float(p['recall_mean'])*100:.3f}%" for p in pp)+'|')
lines+=['','### 达标扫描量：四档实测点的选择','',
'每次构建分别从32/48/64/96中选择达到目标Recall、平均扫描量最少的点，再求三次均值。数值为空表示存在重复未达标。此指标没有插值，也没有补扫更小预算。球面配置在top_c=32可能已明显超过95%，因此不能把该表的小幅扫描节省当成连续、严格等Recall下的优势。','',
'|数据集|配置|query数|Recall门槛|三次选择top_c|平均扫描向量数|','|---|---|---:|---:|---|---:|']
for ds,names in chosen.items():
 for n in names:
  for a in t:
   if (a['dataset'],a['name'])==(ds,n):lines.append(f"|{ds}|{n}|{a['batch']}|{a['target']}|{a['top_cs']}|{float(a['mean_scanned_vectors']):.0f}|" if a['mean_scanned_vectors'] else f"|{ds}|{n}|{a['batch']}|{a['target']}|{a['top_cs']}|未全部达标|")
lines+=['','### SIFT 均衡修复的验收','',
'上轮 Full GPU-ScaNN 的簇大小CV约0.322、最大簇1982。用相同质量预算比较，要求Recall下降≤0.15个百分点、CV/最大簇/空簇不劣于Full，且分区均值<2秒。SIFT_GATES.csv按三次重复最差质量与均衡判断。','',
'|配置|时间(s)|耗时CV|簇大小CV(最差)|最大簇|较Full最大Recall下降(pp)|质量通过|均衡通过|全部通过|','|---|---:|---:|---:|---:|---:|---|---|---|']
for n in ['spherical_f0.5','spherical_f1','cg3_f0.5_t0.1','cg3_f1_t0.1','cg3_f1_t0.02']:
 a=next(r for r in g if r['name']==n)
 lines.append(f"|{n}|{float(a['time_mean']):.3f}|{float(a['time_cv']):.2%}|{float(a['worst_cv']):.4f}|{a['max_cluster']}|{float(a['max_full_recall_drop_pp']):.3f}|{a['recall_pass']}|{a['balance_pass']}|{a['all_pass']}|")
lines += ['',f"16组中同时通过全部门槛的配置数：**{sum(r['all_pass']=='True' for r in g)}**。全量球面训练改善了子采样造成的簇大小不均衡；很小的T可以进一步降低CV，但伴随显著质量下降，不能据此认定问题已解决。",'',
'### 如何解释 T 的结果', '',
'实际更新代码的单位范数权重比为 η=T²(D−1)/(1−T²)。SIFT的T=.02/.05，以及LAION/GIST的T=.02会得到η<1，此时平行方向惩罚反而更低。本轮忠实保留此实现和网格；这些点的严重掉点不能当作“增强平行惩罚失败”的证据。所有T的实际η和真实GT近邻相似度见后文。真实Top10相似度与T控制的优化目标不同，不能把相似度均值直接当成应采用的T。', '',
'### 结论边界与下一步', '',
'- 这次比较的是球面20轮与球面15轮＋3轮CG3的完整分区方案。CG3同时改变中心与最终分配规则，结果不单独归因于求解器误差；A2固定分配下CG节省更新时间/显存的证据仍成立。',
'- 相同seed100的三次重复用于检查耗时和原子归约波动；不代表多随机种子的泛化验证。T按本轮查询表现探索选择，论文最终选型还需独立验证查询或预先固定配置。',
'- 本轮完成48配置、144次正式构建及全部重复质量审计。没有测查询QPS、没有运行量化/STPQ，也没有开展W2。当前结果用于决定分区，不能声称新全链路吞吐已提升。',
'- W2建议优先使用球面分区，并将frac=.5与1的速度/均衡权衡保留在配置表；CG3作为可选路径。SIFT严格均衡门槛若继续保留，需要单独研究分配均衡或更多独立初始化，不能用本轮质量下降配置替代。','',
'### 产物定位','',
'- `SUMMARY.csv` / `BUILD_TRIALS.csv`：三次分区及阶段耗时、峰值、均衡。',
'- `QUALITY_SUMMARY.csv` / `ALL_POINTS.csv`：分预算质量、覆盖率、平均与p95扫描量及每次原始值。',
'- `TARGET_SCAN.csv` / `MEAN_CONTRASTS.csv` / `CONTRASTS.csv` / `SIFT_GATES.csv`：达标扫描量、同预算差值和验收。',
'- `T_EFFECT.png`：T对四档预算Recall的影响，虚线为对应frac球面对照；`RECALL_SCAN.png`：全部配置的质量—扫描量曲线。',
'- `FINAL_AUDIT.json` / `SOURCE_LOCK.json` / 每配置`RESULT.json`：完整性、代码版本指纹、计时/轨迹/标签审计；实际分区保存在本地`.cache/partition_opt/t_sweep/`，不上传数据。','']
text='\n'.join(lines)
(O/'INTERPRETATION.md').write_text('# W1 实验解读\n\n'+text)
r=O/'REPORT.md';old=r.read_text();marker='## W1 结论与分区选型'
if marker in old:old=old[:old.index(marker)]
head,body=old.split('\n',1)
r.write_text(head+'\n\n'+text+'\n## 完整原始汇总\n'+body)
