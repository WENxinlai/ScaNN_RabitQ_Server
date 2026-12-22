"""Consolidate fixed-index conclusions, paired speeds and split robustness."""
from .common import *
from .analyze import table

def main():
 summaries=[];cross=[];migration=[];shortlist=[];recommend=[];storage_cases=[];second=[];native_memory=[];numerical=[]
 for ds in CONFIGS:
  dest=OUT/ds
  if not (dest/'SUMMARY.json').exists():continue
  summaries.append(read(dest/'SUMMARY.json'))
  for k,v in read(dest/'QUALITY.json').items():
   numerical.append(dict(dataset=ds,config_id=k,cuda_recall=v['recall'],offline_recall=v['offline_recall'],cuda_minus_offline_pp=v['cuda_minus_offline_pp'],backend=v['backend'],neighbor_rmse=v['neighbor_rmse'],neighbor_ratio=v['neighbor_ratio']))
  mp=dest/'NATIVE_QUERY_MEMORY.json'
  if mp.exists():
   mr=read(mp)['rows'];native_memory.append(dict(dataset=ds,index_mib=mr[0]['index_bytes']/2**20,retained_workspace_mib=max(r['retained_workspace_bytes'] for r in mr)/2**20,all_retained_mib=max(r['all_retained_native_bytes'] for r in mr)/2**20,max_observed_query_extra_mib=max(r['nvml_observed_extra_mib'] for r in mr)))
  confirmed=read(dest/'CONFIRMED_FIXED_A.json')
  comps=list(csv.DictReader((dest/'PAIRED_TARGET_COMPARISON.csv').open()))
  curves=read(dest/'CURVE_RESULTS.json');native_bytes=read(dest/'NATIVE_ERROR_REFERENCE.json')['resident_bytes']
  mains=[.95,.95814,.97] if ds.startswith('LAION') else [.95,.97]
  if confirmed:
   name=confirmed[0]['config_id'];config=next(c for c in CONFIGS[ds] if c['config_id']==name)
   for t in mains:
    r=next(r for r in comps if r.get('config_id')==name and float(r['target'])==t and r['speed_status']=='PASS')
    recommend.append(dict(dataset=ds,bits=config['bits'],dims=config['dims'],**r))
  for t in mains:
   observed=[r for r in curves if r['family']=='A' and r['recall']>=t]
   row=dict(dataset=ds,target=t)
   for label,is_high in [('low',False),('high',True)]:
    obs=[r for r in observed if (r['resident_bytes']>native_bytes)==is_high]
    tested=[r for r in comps if r['family']=='A' and float(r['target'])==t and r.get('resident_ratio') and (float(r['resident_ratio'])>1)==is_high]
    state='PASS' if any(r['speed_status']=='PASS' for r in tested) else 'INFEASIBLE' if not obs else 'NOT_RETESTED' if not tested else 'FAIL'
    row.update({label+'_memory_reachable':bool(obs),label+'_memory_speed_status':state})
   storage_cases.append(row)
  second.extend(dict(dataset=ds,**r) for r in csv.DictReader((dest/'SECOND_TEMPLATE_GAIN.csv').open()))
  for r in csv.DictReader((dest/'PAIRED_TARGET_COMPARISON.csv').open()):
   if r['family']=='A' and r['cap'] in ['1.0','1.2','1.5']:
    cross.append(dict(dataset=ds,**r))
   if r['quality_status']=='PASS' and r['speed_status']=='PASS':shortlist.append(dict(dataset=ds,**r))
  if ds.startswith('LAION'):
   for r in csv.DictReader((dest/'FIXED_COMPARISONS.csv').open()):migration.append(dict(dataset=ds,**r))
 write_csv(OUT/'FIXED_A_RECOMMENDATIONS.csv',recommend);write_csv(OUT/'LOW_HIGH_MEMORY_CASES.csv',storage_cases);write_csv(OUT/'SECOND_TEMPLATE_GAIN.csv',second)
 write_csv(OUT/'NATIVE_MEMORY_SUMMARY.csv',native_memory)
 write_csv(OUT/'CUDA_OFFLINE_ALIGNMENT.csv',numerical)
 write_csv(OUT/'GPU_SHORTLIST.csv',shortlist);write_csv(OUT/'CROSS_DATASET_PAIRED.csv',cross);write_csv(OUT/'LAION_MIGRATION.csv',migration)
 text='# SphereDedup P4：单模板速度、显存与划分稳健性\n\n'
 text+='## 主要结论\n\n本轮允许码长超过8 bit/dim，核心速度结论仅来自达到同一Recall目标的独立复测。下表的最低显存固定A表示在已测网格上可覆盖全部主目标；不自动意味着各目标都通过独立速度置信检验。\n\n'
 for s in summaries:
  rr=[r for r in recommend if r['dataset']==s['dataset']]
  if rr:
   text+=f"- **{s['dataset']}**：固定 {rr[0]['config_id']}，{float(rr[0]['resident_mib']):.2f} MiB（cuVS索引的 {float(rr[0]['resident_ratio']):.3f} 倍），覆盖全部主目标；独立复测加速 {min(float(r['speedup']) for r in rr):.2f}–{max(float(r['speedup']) for r in rr):.2f} 倍，逐目标速度比95%区间下界均大于1。\n"
  else:text+=f"- **{s['dataset']}**：尚无同一固定A在全部主目标上通过独立速度检验的完整证据，保留各点结果。\n"
 text+='\n单模板是否成立必须同时注明数据集和显存预算；高显存下可行不表示等显存下可替代B。第二模板收益表保留同预算下A不可达而B可达的目标，以及B的可复现吞吐增益。旧四门槛含RMSE和8-bit限制，单独列出，不能由本轮放宽预算的成功替代。\n\n'
 text+=table(summaries,['dataset','curve_points','has_fixed_A','preferred_lowest_memory_fixed_A','preferred_mib','preferred_ratio'])
 text+='\n## 推荐：同一固定A索引覆盖全部主目标且逐点速度通过\n\n'+table(recommend,['dataset','dims','target','resident_mib','resident_ratio','recall','qps','speedup','speedup_low'])+'\n## 低于/高于cuVS索引存储的两档是否同时成立\n\n'+table(storage_cases,['dataset','target','low_memory_reachable','high_memory_reachable','low_memory_speed_status','high_memory_speed_status'])+'\nReachable使用全部曲线观测点；速度PASS只使用已锁定的独立复测。NOT_RETESTED表示存在达标曲线点，但该档没有入选独立复测，不能解释为不可达或速度失败。\n'
 text+='\n## 同目标独立复测\n\n'+table(cross,['dataset','cap','target','config_id','resident_mib','recall','qps','speedup','speedup_low','speed_status'])
 text+='\n## LAION固定A950参数迁移（未重新选参）\n\n'+table(migration,['dataset','a','b','target','a_recall','b_recall','a_target_pass','b_target_pass','a_over_b_speedup','speedup_low','targets_met'])
 text+='\n## 第二模板的额外价值\n\n'+table([r for r in second if r['status'] in ['B_BRIDGES_TARGET','B_CLEAR_GAIN']],['dataset','cap','target','A_point','B_point','B_over_A','low','status'])+'\n仅列B补齐A未达目标或速度提升超过5%且区间下界大于1的情况；完整负结果在SECOND_TEMPLATE_GAIN.csv。固定预算精度与同目标速度是不同问题，不据吞吐优势声称量化误差全面更低。\n'
 data=[];spectra=[]
 for ds in CONFIGS:
  p=OUT/ds/'DATA_AUDIT.json'
  if not p.exists():continue
  a=read(p);data.append(dict(dataset=ds,base=a['n'],dimension=a['d'],queries=a['nquery'],duplicate_queries=a['duplicate_queries'],duplicate_rate=a['duplicate_query_rate'],top1_median=a['gt']['top1_quantiles']['0.5'],source_id_overlap=a['source_id_overlap']))
  spectra.extend(dict(dataset=ds,prefix_dim=int(h),dimension_ratio=int(h)/a['d'],E1=v,partition=a['partition'],spectrum=a['pca']['kind']) for h,v in a['pca']['coverage'].items())
 write_csv(OUT/'SPECTRAL_COVERAGE.csv',spectra)
 text+='\n## 数据来源、划分与质量口径\n\n'+table(data,['dataset','base','dimension','queries','duplicate_queries','duplicate_rate','top1_median','source_id_overlap'])
 text+='\n### 本次实际原生cuVS分区残差谱\n\n'+table(spectra,['dataset','prefix_dim','dimension_ratio','E1'])+'\n上述谱均为本轮底库的未中心化二阶矩；已有DEEP-256的100K球面诊断仅作独立来源对照，不替代本表。\n'
 text+='\nDEEP-256来自CUHK GQR官方归档，原query/GT保留；GQR页面只列维数与规模，未在页面明确GT度量，不能假定其GT与本轮归一化cosine一致。本轮重新计算FP32精确Top100并抽查FP64。DBpedia固定HuggingFace revision '+read(OUT/'DBPEDIA_SOURCE_LOCK.json')['revision']+'，按字典序26分片提取，保留源_id及行号；PCG64 seed100无放回取1K查询，其余999K建库。SAQ Table2/实验节支持该来源与随机移除规则，但未核验作者原query IDs；SAQ原实验平方欧氏/Top100/IVF4096与本轮归一化cosine/Top10/K2000不同。\n'
 text+='\nLAION仅能核验img_emb_0.npy连续行切片，未找到上游打乱、时间排序、官方划分或编码器元数据证据。三个随机seed基于同一已看过图像全集，不称外部独立验证。真实跨集重复保留，曲线每点nonduplicate_recall另报排除完全相同归一化向量查询后的结果。不同seed不择优合并。\n'
 text+='\n每个新划分独立构建原生cuVS分区、PCA和GT；所有方法共享该划分的centers/labels。谱只用base残差未中心化二阶矩，不混用100K球面诊断。PCA、GT、分区及划分ID哈希见各集DATA_AUDIT.json。主CUDA使用FP16头操作数、FP32累加与FP16 beta_head/beta_delta；离线完整FP32重构误差与CUDA实际Recall分开。\n'
 text+='\n### CUDA与离线参考逐配置对齐\n\n'+table(numerical,['dataset','config_id','cuda_recall','offline_recall','cuda_minus_offline_pp','neighbor_ratio'])+'\n离线Stage 2重算FP32查询头部与完整重构表示，CUDA复用FP16查询头部WMMA累计分数并加FP16 beta_delta，二者存在查询舍入、归约次序与偏置差分舍入差异。差异按原样记录，不通过修改预算或种子消除；独立小规模GPU测试另核验同一实际算术下的分数、局部Top-K、Top-R及最终ID。\n'
 text+='\n## 图表及P3重绘\n\n'
 text+='- LAION_HISTORICAL/FIXED_INDEX_CURVES.png/.pdf：单索引曲线；左图在R间择优，另外两图固定R。\n- LAION_HISTORICAL/CROSS_INDEX_BUDGET_SELECTION.png/.pdf：明确跨索引择优，150%三个目标分别A1100/A1050/A1175。\n'
 for ds in CONFIGS:text+=f'- {ds}/figures/{{QPS_RECALL,MEMORY_RECALL,TARGET_QPS,MAXIMUM_RECALL}}.png/.pdf。\n'
 text+='- LAION_SPLIT_ROBUSTNESS.png/.pdf：三个随机划分的固定参数迁移，逐seed报告，目标线不随结果改变。\n'
 text+='\n## 显存、计时与适用范围\n\n常驻主列沿用P3查询所需GPU index storage去重，包含码字、scale、两个FP16偏置、PCA、中心、originals与mapping/zero映射、padding和必要副本。native inventory中标为retained_build_workspace的分配单独列在NATIVE_ERROR_REFERENCE，不计作查询所需索引；进程整体占用不能等同索引MiB。查询额外Torch活跃峰值每点另报，native库未被Torch跟踪的临时分配未据此声称精确峰值。质量/构建进程保留的FP32 base不传入查询函数，CPU索引池换入在预热和计时前完成，无预解码FP16常驻头段替代紧凑B。\n'
 text+='\n'+table(native_memory,['dataset','index_mib','retained_workspace_mib','all_retained_mib','max_observed_query_extra_mib'])+'\n上表补齐原生库实际保留的全部分配。显存上限仍采用事前锁定、较严格的查询索引字节数，不事后用额外workspace扩大A可用预算。NVML额外峰值为独立无计时进程1ms采样观测值，可能漏过瞬时峰值，不能当成精确分配高水位。\n'
 text+='\n同组独占同卡正反序5轮，10组均值中位数/IQR；独立胜出点先锁定再复测。速度CI按5个round成对重采样、保留forward/reverse，质量按query配对，2000次。曲线选择是探索性，复测不重新选择参数。没有共同达标目标不给速度比；超过8-bit以及旧四门槛失败完整保留。\n'
 text+='\n## 磁盘与清理\n\n采用单份DBpedia FP32 memmap、最多3个分片预取、逐片校验提取后删除本轮临时parquet；LAION/DEEP新增归一化输入位于独立/tmp缓存，不持久化整套量化索引，不写全分数矩阵。没有删除旧DEEP-96或其他历史数据。源分片LFS SHA256、源ID文件哈希、下载断点与恢复日志全部保留。\n'
 text+='\n下载发生HTTP/2中断及最后两片的本机代理TLS连接失败，保留全部日志后按分片断点恢复；最后两片使用同revision的直连公开镜像传输，并强制核对事前冻结的官方LFS SHA256。没有更换数据版本、减少数据规模或修改代理服务。独立显存诊断首次出现UInt32索引类型错误，修正为long后重跑该诊断，未影响正式计时结果，失败日志保留。\n'
 text+='\n## 执行与未验证项\n\n1297点完整性及历史文件保护以AUDIT.json为准；统计意义上的速度PASS、目标Recall达标和旧四门槛PASS分别报告。未验证跨编码器/更大数据库/其他GPU的通用最优性，未更新分配器或删除生产实现。\n'
 (OUT/'REPORT.md').write_text(text);print(table(summaries,['dataset','curve_points','preferred_lowest_memory_fixed_A','preferred_mib','preferred_ratio']))
if __name__=='__main__':main()
