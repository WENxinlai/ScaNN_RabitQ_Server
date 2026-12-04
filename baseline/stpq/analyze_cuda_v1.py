import csv,json,collections,statistics
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'V100/stpq/cuda_v1'
NAMES={'fp16':'FP16 (no quantization)','rabitq':'RaBitQ 8-bit','decoupled16':'Decoupled-STPQ, local16','decoupled32':'Decoupled-STPQ, local32','decoupled64':'Decoupled-STPQ, localR','decoupled128':'Decoupled-STPQ, localR'}
COLORS={'fp16':'#e66101','rabitq':'#5e3c99','decoupled16':'#0072b2','decoupled32':'#009e73','decoupled64':'#777777','decoupled128':'#777777'}
def writecsv(path,rows):
 with path.open('w',newline='') as f:
  w=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
raw=[];averaged=[];chosen=[];memory=[];stage=[]
for ds in ('SIFT','GIST','LAION'):
 raw+=list(csv.DictReader((OUT/ds/'POINTS.csv').open()))
 ix=json.loads((OUT/ds/'INDEX.json').read_text());ct=json.loads((OUT/ds/'CONTROL_INDEX.json').read_text())
 for method,bytes_,prep in [('fp16',ct['fp16']['total_resident_bytes'],ct['fp16']['preparation_s']),('rabitq',ct['rabitq']['total_resident_bytes'],ct['rabitq']['preparation_s']),('decoupled',ix['total_resident_bytes'],ix['preparation']['total_s'])]:
  memory.append(dict(dataset=ds,method=method,resident_bytes=bytes_,resident_MiB=bytes_/2**20,preparation_s=prep,fp16_ratio=ct['fp16']['total_resident_bytes']/bytes_))
 for s in csv.DictReader((OUT/ds/'STAGES.csv').open()):stage.append(dict(dataset=ds,**s))
groups=collections.defaultdict(list)
for r in raw:groups[(r['dataset'],int(r['batch']),r['method'],int(r['top_c']))].append(r)
for (ds,b,m,tc),rs in groups.items():
 assert len(rs)==2 and {r['direction'] for r in rs}=={'forward','reverse'}
 assert len(set(r['recall'] for r in rs))==1
 ts=[float(r[f'trial{i}_s']) for r in rs for i in range(3)];t=np.mean(ts)
 averaged.append(dict(dataset=ds,batch=b,method=m,top_c=tc,recall=float(rs[0]['recall']),time_ms=t*1000,qps=b/t,forward_qps=float(rs[0]['qps']),reverse_qps=float(rs[1]['qps']),relative_order_gap=abs(float(rs[0]['time_s'])-float(rs[1]['time_s']))/t))
for ds,b in [('SIFT',1000),('SIFT',10000),('GIST',1000),('LAION',448)]:
 target=.90 if ds=='GIST' else .95
 rs=[r for r in averaged if r['dataset']==ds and r['batch']==b and r['recall']>=target]
 for fam in ('fp16','rabitq','decoupled'):
  pool=[r for r in rs if r['method'].startswith(fam)]
  if pool:
   best=max(pool,key=lambda r:r['qps']);chosen.append(dict(**best,family=fam,target=target))
writecsv(OUT/'ALL_POINTS.csv',averaged);writecsv(OUT/'TARGET_COMPARISON.csv',chosen);writecsv(OUT/'INDEX_STORAGE.csv',memory);writecsv(OUT/'STAGE_BREAKDOWN.csv',stage)
fig,axs=plt.subplots(2,2,figsize=(13,9))
for ax,(ds,b) in zip(axs.flat,[('SIFT',1000),('SIFT',10000),('GIST',1000),('LAION',448)]):
 rs=[r for r in averaged if r['dataset']==ds and r['batch']==b]
 for m in dict.fromkeys(r['method'] for r in rs):
  rr=sorted([r for r in rs if r['method']==m],key=lambda r:r['top_c'])
  ax.plot([r['recall'] for r in rr],[r['qps'] for r in rr],marker='o' if m.startswith('decoupled') else 's',fillstyle='none',markersize=4,linewidth=1.4,color=COLORS[m],label=NAMES[m],linestyle=':' if m.endswith(('64','128')) else '-')
 ax.set_yscale('log');ax.set_xlim(.85,1.0);ax.set_xlabel('recall@10');ax.set_ylabel('QPS');ax.grid(alpha=.2,which='both');ax.set_title(f'{ds} 1M, batch={b}'+(' (image queries)' if ds=='LAION' else ''));ax.legend(fontsize=8)
fig.suptitle('Fixed IVF partition: GPU-resident query comparison');fig.tight_layout();fig.savefig(OUT/'QPS_RECALL.png',dpi=180);plt.close(fig)
fig,ax=plt.subplots(figsize=(9,4.5));width=.24;x=np.arange(3)
for i,m in enumerate(('fp16','rabitq','decoupled')):
 vals=[next(v['resident_MiB'] for v in memory if v['dataset']==ds and v['method']==m) for ds in ('SIFT','GIST','LAION')]
 bars=ax.bar(x+(i-1)*width,vals,width,label={'fp16':'FP16','rabitq':'RaBitQ 8-bit','decoupled':'Decoupled-STPQ'}[m]);ax.bar_label(bars,fmt='%.1f',fontsize=8)
ax.set_xticks(x,['SIFT','GIST','LAION']);ax.set_ylabel('Resident index (MiB)');ax.legend();fig.tight_layout();fig.savefig(OUT/'INDEX_STORAGE.png',dpi=180);plt.close(fig)
# Same tc64 exposes locality/selection overhead without an interpolated recall match.
fig,axs=plt.subplots(2,2,figsize=(12,8));components=['preprocess','coarse','routing','stage1','merge','stage2']
for ax,(ds,b) in zip(axs.flat,[('SIFT',1000),('SIFT',10000),('GIST',1000),('LAION',448)]):
 rr=[r for r in stage if r['dataset']==ds and int(r['batch'])==b and int(r['top_c'])==64];bottom=np.zeros(len(rr))
 for comp in components:
  vals=np.array([float(r[comp]) for r in rr]);ax.bar(range(len(rr)),vals,bottom=bottom,label=comp);bottom+=vals
 ax.set_xticks(range(len(rr)),['local'+r['local_k'] for r in rr]);ax.set_ylabel('CUDA event time (ms)');ax.set_title(f'{ds}, batch={b}, top_c=64');ax.legend(fontsize=7)
fig.tight_layout();fig.savefig(OUT/'STAGE_BREAKDOWN.png',dpi=180);plt.close(fig)
lines=['# Decoupled-STPQ CUDA v1：固定分区端到端验证','', '## 实验目的与范围','', '验证离线质量达标的短维粗排＋8-bit尾码精排，能否在实际V100上超过全维FP16查询。全部实现位于 `baseline/stpq/`，没有修改根目录生产代码。SIFT/GIST/LAION分别固定Dhead/R=64/128、160/64、256/128；每簇保留16、32或R。统一FP32内积选簇、cosine GT、top_c=16/24/32/48/64/96/128。','', 'GPU4独立进程串行。每配置正反顺序各预热2次＋3×3平均wall-clock同步计时；下表聚合两轮共18次调用。计入FP32 query到GPU输出的全部预处理、路由、动态分配、扫描、归并与精排。索引准备、IO、传输、GT、JIT排除，准备成本单列。全部280条正/反序记录保存在各数据集POINTS.csv；140个聚合点保存在ALL_POINTS.csv。', '', '## 目标Recall下最快实测配置','', '按达标要求选择本网格最快实测点，不插值，也不声称各点Recall完全相等。', '', '| 数据集 / batch | 方法 | top_c | Recall@10 | QPS | 相对FP16 |','|---|---|---:|---:|---:|---:|']
for r in chosen:
 fp=next(v for v in chosen if v['dataset']==r['dataset'] and v['batch']==r['batch'] and v['family']=='fp16')
 lines.append(f"| {r['dataset']} / {r['batch']} | {NAMES[r['method']]} | {r['top_c']} | {r['recall']:.3%} | {r['qps']:,.0f} | {r['qps']/fp['qps']:.3f}× |")
lines+=['','## 数值与质量检查','','小规模边界（空簇、短簇、不完整query tile、所有LOCAL_K）通过；所有数据集top_c32/48/64的9组CUDA最终Recall均与独立PyTorch参考一致。LOCAL_K=R复现v2历史质量。具体最终ID集合、粗排候选集合一致率保留于各QUALITY.json；FP32累加次序会使极少量粗排边界候选不同，不能宣称每个中间量逐位一致。','', 'LOCAL_K=16/32是有损局部截断，不等同于精确全局Top-R；质量对照保留localR。SIFT使用10000条独立query，GIST1000条，LAION448条独立image query。LAION不是此前text→image OOD测试。', '', '## 常驻存储与准备成本','', '| 数据集 | 表示 | 常驻MiB | FP16/当前存储 | 准备秒（单次） |','|---|---|---:|---:|---:|']
for r in memory:lines.append(f"| {r['dataset']} | {r['method']} | {r['resident_MiB']:.2f} | {r['fp16_ratio']:.3f}× | {r['preparation_s']:.3f} |")
lines+=['','常驻量按查询必要张量实际字节求和，含编码/向量、中心、原始ID、offset、旋转矩阵、校正或group scales；不包含共同输入、诊断副本、query、临时空间及内存池。所有方法都长期保留FP32中心以统一路由。准备时间从已在GPU的输入/分区开始，分别生成表示/布局；STPQ包含PCA。这里只观察一次，不能当作三次完整fresh-build结论，也不含已缓存分区的训练时间。', '', '## 实现与成本解释', '', 'Stage1：一个64线程block处理一个簇的一组32条query，16条候选一块，沿head维度每64维加载；FP16 WMMA、FP32累加，每条query维护LOCAL_K个分数/ID。Stage1输出后，使用有序分数/ID键和GPU topk归并全局R。Stage2每query四个warp，对R个候选读取int8尾码与half scale，恢复为half再做FP32尾部内积，加上粗排分数，输出Top10。','', '减少维度同时增加了局部Top-R候选维护和全局归并工作。阶段图单独采集CUDA event，不代替正式QPS。编译资源记录显示local16/32/64/128分别使用93/124/254/255寄存器，local128另有192字节栈；较大局部候选数会带来更高的选择/寄存器成本。资源记录支持优化方向，尚不等同硬件性能计数器的因果结论。', '', '基线FP16/RaBitQ复用现有已接纳scan：SIFT小v9、大v8；LAIONv6q32。GIST通过STPQ目录内独立副本放宽维度到960，使用90KiB共享内存，尚未针对GIST调优。RaBitQ按32768向量外层块准备以限制临时显存；保持8-bit、128候选t、原生旋转和校正。查询路由统一FP32，不能直接复用旧五方法曲线数值。','', '## 文件与复现','', '- 实现：`baseline/stpq/build_decoupled.py`、`decoupled.py`、`decoupled_stage1.cu`、`tail8_rerank.cu`。','- 基线：`baseline/stpq/baselines_cuda.py`及两个960维隔离扩展。','- 入口：`baseline/stpq/bench_decoupled.py --dataset SIFT/GIST/LAION`；后台串行：`run_cuda_v1.py`。','- 协议：`baseline/stpq/CUDA_V1_PROTOCOL.md`；环境TCR，GPU4 V100，CUDA arch7.0。','- 缓存：`.cache/stpq/cuda_v1/{dataset}/decoupled.pt`；固定数据/分区来源见各MANIFEST。缓存/数据不上传Git。','- 图：`QPS_RECALL.png`、`INDEX_STORAGE.png`、`STAGE_BREAKDOWN.png`。','- 正式性能通过与否以本表为准；离线Go、维度比和内存压缩均不能替代端到端加速结论。']
lines += ['', '## 本轮结论与适用范围', '',
 'SIFT两个batch未达到超过FP16的性能目标，最快达标配置分别为FP16吞吐的0.753×、0.713×。GIST达到7.188×，LAION同模态达到1.472×。这支持继续研究高维同模态场景；当前实现尚不能作为三个数据集通用的加速替代。GIST倍数针对本轮960维工程扩展基线，不能直接解释为PCA降维本身的独立收益。', '',
 'LAION的达标最快点使用local32/top_c48，Recall95.893%；FP16最快达标点为top_c32、95.491%。相同top_c48时，FP16为96.942%，局部截断后的STPQ下降约1.049个百分点。SIFT batch10000的local16/top_c32相对同预算FP16下降0.561个百分点。它们通过本轮目标Recall门槛，但不能声称保留了v2的无截断质量。GIST local16/top_c64相对FP16下降0.220个百分点。', '',
 '### 保留完整局部候选的质量对照', '',
 '下表仅选择LOCAL_K=R路径；每簇保留R足以得到所访问簇内的全局Top-R粗排候选，仍受到降维粗排和尾码量化影响。', '',
 '| 数据集 / batch | LOCAL_K | top_c | Recall@10 | QPS | 相对达标FP16 |',
 '|---|---:|---:|---:|---:|---:|']
for ds,b in [('SIFT',1000),('SIFT',10000),('GIST',1000),('LAION',448)]:
 lk=64 if ds=='GIST' else 128
 pool=[r for r in averaged if r['dataset']==ds and r['batch']==b and r['method']==f'decoupled{lk}' and r['recall']>=(.90 if ds=='GIST' else .95)]
 r=max(pool,key=lambda r:r['qps']);fp=next(v for v in chosen if v['dataset']==ds and v['batch']==b and v['family']=='fp16')
 lines.append(f"| {ds} / {b} | {lk} | {r['top_c']} | {r['recall']:.3%} | {r['qps']:,.0f} | {r['qps']/fp['qps']:.3f}× |")
lines += ['', '### 耗时解释及下一步', '',
 '在top_c64/local16的独立event诊断中，SIFT两个batch的尾部精排约占事件总时长12%，GIST约7%，LAION约6%；先前“Stage2开销<5%”的假设未得到普遍支持。SIFT维度仅128，粗排减维节省较小，而维护16/32/128个局部候选、全局归并与第二次精排均有额外成本。优先优化局部候选选择与归并；随后对GIST比较合理调优的全维FP16基线，分离维度缩减与kernel资源组织的收益。以上为下一阶段建议，本轮未增加性能网格。', '',
 '### 复核与边界修复', '',
 '6个正反序差异超过5%的初始配置另做同卡反序复核，结果在RECHECK_POINTS.csv。SIFT的3个点仍存在波动（batch1000的FP16/top_c16、RaBitQ/top_c16/64），均未用于目标Recall比较的最佳点。主图统一使用正式正反序平均，不替换为复核最快值。', '',
 'GIST有67条样本残差为零；原RaBitQ会产生无限校正系数。本轮在隔离适配器中将这些向量的残差贡献设为零，精确返回中心得分，并重新完成GIST正式测量和数值核验。旧结果仅保留在attempts/GIST_before_zero_residual_fix，不进入汇总。各数据集BASELINE_OUTPUT_AUDIT.json记录4条query对完整候选集合的FP16/RaBitQ结果核验。', '',
 '归档时将原融合量化算子原样提取到baseline/stpq/rabitq_quantization.py/.cu，消除对其他未提交开发文件的依赖。QUANTIZER_EXTRACTION_AUDIT.json确认128/512/960维候选评分、编码、校正量和范数逐位一致；正式查询kernel不变。原MANIFEST保留测量时源码哈希，FINAL_AUDIT记录归档后源码哈希及生产代码保护检查。']
(OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
print(json.dumps(chosen,indent=2))
