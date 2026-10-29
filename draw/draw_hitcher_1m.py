"""Summarize the completed host-to-host T2I experiment; no curve extrapolation."""
import argparse,csv,hashlib,json,sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'baseline/hitcher_adapter'))
from common import sha,write,check_sources
p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);a=p.parse_args();run=a.run.resolve()
s=json.loads((run/'STATUS.json').read_text());o=json.loads((run/'OURS.json').read_text());assert s['status']==o['status']=='complete'
assert len(s['measurements'])==22 and len(o['measurements'])==50
assert not any(r['interference'] for r in s['runs'])
check_sources(json.loads((run/'SOURCE_HASHES.json').read_text()))
rows=[]
for method,points,knob in [('Ours',o['measurements'],'top_c'),('Hitcher',s['measurements'],'nprobe')]:
 for z in points:
  trials=[t for t in z['trials'] if t['rep']>=0];assert len(trials)==5 and all(t['valid'] for t in z['trials'])
  assert np.isclose(z['qps'],z['batch_size']/np.median([t['seconds'] for t in trials]))
  if method=='Hitcher':
   for t in z['trials']:
    assert sha(t['ids_path'])==t['ids_sha256']
    assert sha(t['ids_path'].removesuffix('.ids')+'.scores')==t['scores_sha256']
  else:
   for t in z['trials']:assert sha(t['output'])==t['output_sha256']
  rows.append(dict(method=method,batch_size=z['batch_size'],parameter=knob,budget=z[knob],recall_at_10=z['recall_at_10'],min_trial_recall=min(t['recall_at_10'] for t in trials),qps=z['qps'],median_ms=z['timing']['median_s']*1000,q25_ms=z['timing']['q25_s']*1000,q75_ms=z['timing']['q75_s']*1000,relative_iqr=(z['timing']['q75_s']-z['timing']['q25_s'])/z['timing']['median_s']))
with (run/'ALL_POINTS.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
targets=[]
for batch in [1000,10000]:
 for target in [.85,.90,.95,.98,.99]:
  for method in ['Ours','Hitcher']:
   ok=[r for r in rows if r['method']==method and r['batch_size']==batch and r['min_trial_recall']>=target]
   best=max(ok,key=lambda r:r['qps']) if ok else None
   targets.append(dict(batch_size=batch,target=target,method=method,best=best))
write(run/'RECALL_TARGETS.json',targets)
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
fig,axes=plt.subplots(1,2,figsize=(12,4.5))
for ax,batch in zip(axes,[1000,10000]):
 for method,color,marker,style in [('Ours','#0072B2','o','-'),('Hitcher','#D55E00','s','--')]:
  r=sorted([r for r in rows if r['method']==method and r['batch_size']==batch],key=lambda r:r['budget'])
  ax.plot([z['recall_at_10'] for z in r],[z['qps'] for z in r],color=color,marker=marker,linestyle=style,markersize=5,markerfacecolor='white',label=method)
 ax.set(xlabel='recall@10',ylabel='QPS',title=f'T2I 1M, batch={batch}',xlim=(.85,1.001),yscale='log');ax.grid(True,which='major',alpha=.25);ax.legend()
fig.suptitle('Host-to-host complete query — measured points, median of 5 runs')
fig.tight_layout();fig.savefig(run/'QPS_RECALL_OURS_HITCHER.png',dpi=180);plt.close(fig)
lines=['# T2I 1M：Ours / Hitcher 完整查询结果','',
'## 目的与比较边界','',
'本轮验证论文 Zenodo 版 Hitcher 在百万规模下能否输出正确近邻，并与当前 Ours 比较完整批处理时间。共同输入为已归一化的主存 query，终点为主存中的完整邻居 ID/分数；包含上传、任务准备、扫描、局部/最终 top-k、合并和回传。旧GPU-only曲线保持不变。','',
'两方法同一V100、同一24逻辑核亲和性、独立进程串行；每档预热2次、5次测量。Hitcher固定FP32/nlist1000/CPU offload/官方CC与hitch-ride调度，使用归档加已披露的输出补丁；Ours固定P0/8-bit/v6q32 alias/histogram。完整原始点在ALL_POINTS.csv，每次结果保存在缓存并有SHA。','',
'## 完成结果','',
f"- Ours完成50个配置，Hitcher完成22个配置；所有配置的7次输出（含预热）均无非法或重复ID。同卡监控未见竞争，Ours索引P0核对通过。",
f"- Hitcher nprobe1000全簇检索的严格ID Recall："+', '.join(f"batch{r['batch_size']}={r['recall_at_10']:.6f}" for r in rows if r['method']=='Hitcher' and r['budget']==1000)+'。',
'- 图中连线连接实测点；未补造中间点。高Recall未达标的方法在对应目标表中写“未达到”。','',
'## 达到相同Recall门槛时的最快实测配置','',
'每个配置要求5次实测Recall均达到门槛；按中位数QPS选最快点。扫描网格有限，比较不代表所有可能参数下的最优性能。','',
'| batch | Recall门槛 | Ours QPS / top_c | Hitcher QPS / nprobe | Ours/Hitcher |','|---:|---:|---:|---:|---:|']
for batch in [1000,10000]:
 for target in [.85,.90,.95,.98,.99]:
  pair=[next(z['best'] for z in targets if z['batch_size']==batch and z['target']==target and z['method']==m) for m in ['Ours','Hitcher']]
  fields=[f"{z['qps']:,.0f} / {z['budget']}" if z else '未达到' for z in pair]
  ratio=f"{pair[0]['qps']/pair[1]['qps']:.2f}×" if all(pair) else '—'
  lines.append(f'| {batch} | {target:.2f} | {fields[0]} | {fields[1]} | {ratio} |')
lines+=['','## 索引准备与内存','',
f"Hitcher本次单次索引准备 {s['hitcher_index']['prepare']['total_prepare_s']:.3f}s，包含CPU训练、分配、布局和序列化；Ours本次索引准备 {o['index_prepare_s']:.3f}s，包含base上传、聚类、量化和布局，额外复制并保存缓存 {o['serialize_and_copy_s']:.3f}s。这些是单次准备记录，不能替代多次fresh-build统计。加载与host query准备分列在原始JSON，各方法预热原始时间保留。缓存索引已保存，后续无需重建Hitcher图或分区。",
'', '| 进程 | CPU RSS采样峰值 GiB | GPU进程采样峰值 MiB |','|---|---:|---:|']
for method in ['ours','hitcher']:
 rr=[r for r in s['runs'] if r['tag']==method or r['tag'].startswith(method+'_b')]
 lines.append(f"| {method} | {max(r['cpu_rss_sample_peak_bytes'] for r in rr)/2**30:.3f} | {max(r['gpu_process_sample_peak_mib'] for r in rr)} |")
lines+=['','采样峰值包含相应进程初始化/加载/查询阶段，是过程占用的采样下界，不能当作精确构建峰值、查询峰值或索引净存储。索引数据规模、主存固定缓冲和内存池的差异仍需单独分析。','',
'## 如何解释结果','',
'本轮比较的是“官方归档＋完整输出适配＋当前固定调度参数”在有限batch任务下的表现。Hitcher使用未量化FP32向量、1000簇、CPU/GPU协作；Ours使用8-bit表示、2000簇。质量对齐后可比较整体任务时间，无法仅由这些曲线判断某一个共享数据kernel的优劣。',
'',
'归档GPU searchWork每轮先收集top任务，默认等待阈值10ms；有限batch的top任务耗尽后，该等待仍可能影响后续bottom任务。该行为来自源码检查，其实际耗时占比尚未profiling，不能把全部差距归于它。主存结果合并也是本轮新增适配环节，需要在后续耗时拆解中单列。',
'',
'建议下一阶段先拆解Hitcher的组批等待、CPU分担、GPU扫描、局部top-k、回传和主存合并；如要调整等待阈值、CPU offload或组批尺寸，先确认新的性能网格。若同Recall点较稀疏，可在原索引上补中间nprobe，但本轮不擅自增点。','',
'## 来源与失败记录','',
'正式产物见本目录STATUS.json、OURS.json和全部逐点JSON；输入指纹见上级DATA.json，源码和共享库见SOURCE_HASHES.json。formal_001已完成Hitcher构建，但Ours在JIT加载前因PATH中缺少ninja失败；修正环境后formal_002完成Ours及部分Hitcher点，随后发现同卡竞争。续跑仅继承监控通过的配置，使用相同GPU、CPU亲和性、索引和数值实现，排除受干扰配置；各次尝试和继承映射完整保留。','']
(run/'REPORT.md').write_text('\n'.join(lines))
write(run/'PLOT_SOURCES.json',dict(source_files={str(run/n):sha(run/n) for n in ['STATUS.json','OURS.json','ALL_POINTS.csv']},plot_script_sha256=sha(__file__),no_extrapolation=True,points=72,timing='host-to-host median of five runs'))
print(run/'QPS_RECALL_OURS_HITCHER.png')
