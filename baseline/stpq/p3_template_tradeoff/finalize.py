"""Consolidate completed datasets without changing measurements or selection."""
from .common import *
from .analyze import table

def csvrows(name):
 with (OUT/name).open() as f:return list(csv.DictReader(f))

def main():
 assert all((OUT/p/'COMPLETE.json').exists() for p in ['', 'OPENAI', 'DEEP'])
 decisions=csvrows('TEMPLATE_DECISION.csv')
 primary=[r for r in decisions if r['primary']=='True']
 assert len(primary)==3
 success=all(r['status']=='PASS' for r in primary)
 root=(OUT/'REPORT.md').read_text()
 marker='<!-- CONSOLIDATED_SUMMARY -->'
 if marker in root:root=root.split(marker,1)[1].split('<!-- END_CONSOLIDATED_SUMMARY -->',1)[1].lstrip()
 head='# P3 最终结论与补充数据集\n\n'
 head+='**单一非退化 Mode A 在本轮主判据下'+('成立。' if success else '不能成立；保留现有生产实现。')+'** '
 head+='主判据是 LAION 的实际显存≤RaBitQ，Recall目标0.95/0.95814/0.97全部可达，且独立复测吞吐保留率与对RaBitQ速度置信区间同时通过。\n\n'
 head+=table(primary,['target','A_point','all_point','A_retention','A_retention_low','A_retention_high','A_speed_native','A_speed_native_low','status'])+'\n\n'
 head+='以下“最低A显存”仅表示已测网格中达到Recall目标所需存储，不代表同时通过95%吞吐判据。\n\n'
 cap=read(OUT/'NATIVE_ERROR_REFERENCE.json')['resident_bytes']/2**20
 lowest=min(v['resident_mib'] for v in read(OUT/'QUALITY.json').values())
 head+=f'本轮最小STPQ常驻为{lowest:.6f} MiB；RaBitQ的75%上限为{cap*.75:.6f} MiB。码字平均位宽不含元数据，不能直接把6/8解释为满足75%实际显存上限。\n\n'
 head+=table(primary,['target','minimum_A_mib','minimum_A_native_ratio','LD_point','LD_gain','LD_gain_low','LD_gain_high','LD_clear_gain','B3_point','B3_gain','B3_gain_low','B3_gain_high','B3_clear_gain'])+'\n\n'
 upper=[r for r in decisions if r['memory_cap_factor'] in ['1.2','1.5'] and r['target'] in ['0.95','0.95814','0.97']]
 head+='## 放宽显存后的单模板判定\n\n'+table(upper,['memory_cap_factor','target','A_point','A_retention','A_retention_low','A_retention_high','A_speed_native_low','status'])+'\n\n'
 minimum=csvrows('A_MINIMUM_STORAGE_EVIDENCE.csv')
 head+='在已测网格中进一步筛选达到95%吞吐点估计与快于native的最低A存储，见下表。没有进入锁定胜出点复测的候选仅记EXPLORATORY_ONLY，不能宣称已证明最小显存超支；也不外推未测切分。\n\n'
 head+=table([r for r in minimum if r['memory_cap_factor']=='1.5' and r['target'] in ['0.95','0.95814','0.97']],
  ['target','minimum_observed_point','resident_mib','native_memory_ratio','independent_retest','status'])+'\n\n'
 intermediate=csvrows('INTERMEDIATE_CAP_EXPLORATION.csv')
 feasible=[]
 for cap_value in sorted({float(r['cap_mib']) for r in intermediate}):
  rr=[r for r in intermediate if float(r['cap_mib'])==cap_value]
  if len(rr)==3 and all(r['point_estimate_pass']=='True' for r in rr):feasible=rr;break
 head+='按各已测配置的实际字节数额外检查中间显存上限，最小的三目标点估计可行档如下。它属于曲线后探索，不替代事前锁定的五档主检验；NOT_RETESTED表示该档相关点不全在27点独立复测集合中，不能据此宣称最小预算已获置信验证。\n\n'
 head+=table(feasible,['cap_mib','cap_ratio','target','A_point','all_point','point_estimate_pass','ci_status'])+'\n\n'
 mainpoint=csvrows('MAIN_POINT_COMPARISON.csv')
 passed=[r['config_id'] for r in mainpoint if r['quality_pass']=='True']
 head+='旧协议固定主点四门槛同时通过：'+(', '.join(passed) if passed else '无')+'。系统权衡中的达标QPS仅按Recall和实际存储筛选，不能替代旧协议的近邻RMSE门槛。\n\n'
 paired=csvrows('PAIRED_TARGET_COMPARISON.csv')
 head+='## 100%显存上限下的独立配对复测\n\n'
 head+=table([r for r in paired if r['memory_cap_factor']=='1.0' and r['family'] in ['A_nonempty','B3','all'] and r['target'] in ['0.95','0.95814','0.97']],
  ['target','family','config_id','top_c','R','resident_mib','recall','qps','native_speedup','native_speedup_low','native_speedup_high','target_pass'])+'\n\n'
 head+='## OpenAI-ArXiv：新增严格等码长与等粗筛宽度对照\n\n'
 oq=read(OUT/'OPENAI/QUALITY.json');orows=read(OUT/'OPENAI/CURVE_RESULTS.json')
 osummary=[]
 for name,v in oq.items():
  r=next(x for x in orows if x['config_id']==name and x['top_c']==64 and x['R']==64)
  osummary.append(dict(config_id=name,**{k:v[k] for k in ['average_bits','stage1_dim','resident_mib','recall','loss_pp','neighbor_ratio','old_quality_pass']},qps=r['qps']))
 head+=table(osummary,['config_id','average_bits','stage1_dim','resident_mib','recall','loss_pp','neighbor_ratio','qps','old_quality_pass'])+'\n\n'
 with (OUT/'OPENAI/EQUAL_PAYLOAD_WIDTH_COMPARISON.csv').open() as f:equal=list(csv.DictReader(f))
 head+='A7333与B7333均为7.333 bit/dim、256D粗筛。固定top_c=64下三档R的同预算速度比及配对区间（主点R=64）：\n\n'
 head+=table([r for r in equal if r['top_c']=='64'],['top_c','R','A_recall','B_recall','recall_delta_pp','recall_ci95_pp','A_over_B_qps','low','high'])+'\n\n'
 head+='完整显存不完全相等，因为FP16段没有逐向量scale，而紧凑三段各有scale。此对照同卡同预算、同轮重新实测；补充曲线择优未做LAION式独立胜出点复测。\n\n'
 with (OUT/'OPENAI/QUALITY_ELIGIBLE_TARGETS.csv').open() as f:oqt=list(csv.DictReader(f))
 head+='OpenAI在Recall≥0.97501且同时通过旧四门槛的已测最快点（探索性择优）：\n\n'
 head+=table([r for r in oqt if r['target']=='0.97501' and r['gate']=='old_quality_pass'],['config_id','status','top_c','R','recall','qps'])+'\n\n'
 head+='## DEEP：放宽码长仍须独立验收\n\n'
 dq=list(read(OUT/'DEEP/QUALITY.json').values())
 head+=table(dq,['config_id','average_bits','resident_mib','recall','loss_pp','neighbor_ratio','old_quality_pass','relaxed_payload_quality_pass'])+'\n\n'
 head+='位宽以原始96D为分母，native显存包含128D padding。旧≤8bit门槛不放宽；扩展对照仍按相同预算FP16损失≤0.20pp和同分区RMSE验收。高探测预算结果另见DEEP/PER_POINT_QUALITY.csv。\n\n'
 with (OUT/'DEEP/PER_POINT_QUALITY.csv').open() as f:deep_points=list(csv.DictReader(f))
 head+=f'DEEP全部{len(deep_points)}个STPQ预算点中，放宽码长后通过其余质量门槛的点数为{sum(r["relaxed_payload_quality_pass"]=="True" for r in deep_points)}；保留全部失败结果。\n\n'
 head+='## 跨数据集证据边界\n\n'
 head+='Cohere/GIST只读复用P2同预算有限oracle结果，未将历史QPS拼入本轮曲线；具体来源、哈希、切分与实际MiB见HISTORICAL_CROSS_DATASET.csv。LAION-Text发现原始向量与频谱，但未找到可核验的独立query/GT，因此不开展性能测试，也不临时拆分已看过的数据。\n\n'
 head+='## 执行与恢复\n\n'
 head+='LAION完成601个点，OpenAI完成338个点，DEEP完成24个点，共963个合法曲线点；LAION另外完成锁定胜出点的独立交错复测。所有超码长、低质量及不可行点均保留。'
 head+='启动期间CUDA_HOME缺失、DEEP设备预约竞争，以及LAION首个探测档结束后的元数据合并错误均有原始失败日志；前两项发生在正式计时前，后者保留已有计时并在原GPU恢复，没有丢弃不利结果。'
 head+='独立合成枚举另核验全部33个形状的簇内筛选、Top-R候选集合与最终ID。最初逐位置比较Top-R排序触发近同分项顺序交换（例如分差约1.1e-8），候选集合及最终ID不变；原诊断保留为INDEPENDENT_MISMATCH文件，最终检查明确区分集合一致性与舍入导致的排序置换。'
 head+='本轮性能结论针对实际生产B3及隔离实验内核，不将通用实现与生产特化的差异归结为位宽模板的普遍定理。\n\n'
 head+='LEGAL_SPLIT_COUNTS.csv统计精确码长、32D对齐的数学切分数量（非空与含退化分别列出）；不代表这些切分已具备CUDA支持或都做过测速。GPU结论仅覆盖锁定网格。\n\n'
 head+='图表路径：figures/{QPS_RECALL,MEMORY_RECALL,TARGET_QPS,MAXIMUM_RECALL}.{png,pdf}；OPENAI/figures/QPS_RECALL.{png,pdf}；DEEP/figures/QPS_RECALL.{png,pdf}。'
 head+='输入、源码、运行设备和历史保护检查见AUDIT.json；实际组计时同步边界、常驻与进程显存区别见DATA_DICTIONARY.md。\n\n'
 (OUT/'REPORT.md').write_text(marker+'\n'+head+'<!-- END_CONSOLIDATED_SUMMARY -->\n\n'+root)
 print(table(primary,['target','A_point','A_retention','A_speed_native','status']))
 print(table(osummary,['config_id','resident_mib','recall','neighbor_ratio','qps','old_quality_pass']))

if __name__=='__main__':main()
