"""Observed-point aggregation, strict Pareto plots and transparent provenance."""
import csv
import json
import math
from collections import defaultdict
import numpy as np
from .common import *
from baseline.e2e_dedup.metrics import pareto_frontier

def read(path):return list(csv.DictReader(path.open()))
def number(v):return None if v in ('',None) else float(v)
def memory(build):
    return dict(index_resident_mib=build.get('index_resident_bytes',build.get('resident_gpu_bytes',build.get('centroid_gpu_bytes',0)))/2**20,
        resident_gpu_mib=build.get('resident_gpu_bytes',build.get('centroid_gpu_bytes',0))/2**20,
        resident_cpu_accounted_mib=(build.get('usearch_native_memory_bytes',0)+build.get('cpu_vector_bytes',0)+build.get('partition_vectors_bytes',0)+(build.get('original_vectors_bytes',0) if 'cpu_vector_bytes' not in build else 0))/2**20)

def collect():
    points=[];builds=[];archive=ROOT/'V100/e2e_dedup/presentation/POINTS.csv';ash=file_sha(archive);seen=set()
    saved=OUT/'archive/POINTS_SOURCE.csv';saved.parent.mkdir(parents=True,exist_ok=True)
    if not saved.exists():saved.write_bytes(archive.read_bytes())
    assert file_sha(saved)==ash
    for old in read(archive):
        ds=old['dataset'];method=old['method'];batch=int(old['batch']);tau=float(old['tau'])
        if ds not in ['LAION','GIST'] or method not in ['nemo','semhash']:continue
        if batch not in data_spec(ds)[0] or tau not in data_spec(ds)[1]:continue
        name=f'{ds}_{method}'
        if method=='nemo':name+=f'_k{int(old["configuration"].rsplit("clusters",1)[1])}'
        bp=ROOT/'V100/e2e_dedup/runs'/name/'BUILD.json';b=json.loads(bp.read_text())
        saved_build=OUT/'archive'/f'{name}_BUILD.json'
        if not saved_build.exists():saved_build.write_bytes(bp.read_bytes())
        assert file_sha(saved_build)==file_sha(bp)
        r={**old,**memory(b), 'source':'archived','source_file':str(saved.relative_to(ROOT)), 'source_sha256':ash,'archive_original_path':str(archive.relative_to(ROOT)),
            'source_job':name,'partition':'native','grid_family':'archived'}
        for key in ['tau','duplicate_recall','precision','f1','agreement','median_s','q1_s','q3_s','qps','build_s']:r[key]=number(r[key])
        r['batch']=batch;points.append(r)
        if name not in seen:
            builds.append(dict(dataset=ds,method=method,partition='native',job=name,source='archived',build_s=b['build_s'],**memory(b),source_file=str(saved_build.relative_to(ROOT)),source_sha256=file_sha(bp),archive_original_path=str(bp.relative_to(ROOT))));seen.add(name)
    for result in sorted((OUT/'runs').glob('*/RESULT.json')):
        dest=result.parent; rawp=dest/'RAW.csv'
        if not rawp.exists():
            b=json.loads((dest/'BUILD.json').read_text());ds,method=dest.name.split('_')[:2]
            builds.append(dict(dataset=ds,method=method,partition='native',job=dest.name,source='measured',build_s=b['build_s'],**memory(b),source_file=str((dest/'BUILD.json').relative_to(ROOT)),source_sha256=file_sha(dest/'BUILD.json')))
            continue
        raw=read(rawp);b=json.loads((dest/'BUILD.json').read_text());groups=defaultdict(list)
        for r in raw:groups[r['configuration']].append(r)
        for rr in groups.values():
            assert len(rr)==10 and sorted(r['direction'] for r in rr)==['forward']*5+['reverse']*5
            seconds=np.array([float(r['seconds']) for r in rr]);assert np.isfinite(seconds).all() and (seconds>0).all()
            assert len({r['flags_sha256'] for r in rr})==1
            row={k:v for k,v in rr[0].items() if k not in ['seconds','direction','rep','qps']}
            row.update(batch=int(row['batch']),tau=float(row['tau']),median_s=float(np.median(seconds)),q1_s=float(np.quantile(seconds,.25)),q3_s=float(np.quantile(seconds,.75)),qps=int(row['batch'])/float(np.median(seconds)),build_s=b['build_s'],**memory(b),source_file=str(rawp.relative_to(ROOT)),source_sha256=file_sha(rawp))
            if row['method']=='ours':row['effective_R']=min(int(row['R']),int(row['top_c'])*LK[row['dataset']])
            for key in ['duplicate_recall','precision','f1','agreement']:row[key]=number(row[key])
            points.append(row)
        first=raw[0];builds.append(dict(dataset=first['dataset'],method=first['method'],partition=first['partition'],job=dest.name,source='measured',build_s=b['build_s'],partition_s=b.get('partition_s'),quantization_layout_s=b.get('quantization_layout_s'),**memory(b),source_file=str((dest/'BUILD.json').relative_to(ROOT)),source_sha256=file_sha(dest/'BUILD.json')))
    return points,builds

def strict(rows):
    front=pareto_frontier(rows);unique={}
    for r in front:unique.setdefault((float(r['duplicate_recall']),float(r['qps'])),r)
    result=sorted(unique.values(),key=lambda r:float(r['duplicate_recall']))
    assert all(a['duplicate_recall']<b['duplicate_recall'] and a['qps']>b['qps'] for a,b in zip(result,result[1:]))
    return result

def main():
    points,builds=collect();csv_write(OUT/'POINTS.csv',points);csv_write(OUT/'BUILD_COMPARISON.csv',builds)
    groups=defaultdict(list)
    for r in points:
        if r['method']=='ours' and r['partition']!='spherical':continue
        groups[(r['dataset'],r['batch'],r['tau'],r['method'])].append(r)
    fronts={k:strict(v) for k,v in groups.items()};csv_write(OUT/'PARETO_POINTS.csv',[r for vv in fronts.values() for r in vv])
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names=dict(ours='Ours',nemo='NeMo Curator',semhash='SemHash');colors=dict(ours='#0072B2',nemo='#D55E00',semhash='#009E73');markers=dict(ours='o',nemo='s',semhash='^')
    for ds in ['LAION','COHERE','GIST']:
        batches,taus=data_spec(ds);fig,axes=plt.subplots(len(taus),len(batches),figsize=(6.1*len(batches),4.1*len(taus)),squeeze=False)
        for i,tau in enumerate(taus):
            for j,batch in enumerate(batches):
                ax=axes[i,j]
                for method in ['ours','nemo','semhash']:
                    ff=fronts.get((ds,batch,tau,method),[])
                    if ff:ax.plot([r['duplicate_recall'] for r in ff],[r['qps'] for r in ff],color=colors[method],marker=markers[method],label=names[method],linewidth=1.8,markersize=4)
                ax.set(xlim=(.90,1.00),yscale='log',xlabel='Query-level duplicate recall',ylabel='QPS',title=f'{ds}: Q={batch:,}, tau={tau:g}');ax.grid(alpha=.2)
                if ax.lines:ax.legend()
        fig.suptitle('End-to-end semantic deduplication: large batches',fontsize=14)
        fig.text(.5,.012,'Ours: spherical partition + equal-storage STPQ v3. Host-to-host; FP64 witness verification.\nObserved strict Pareto points; archived LAION/GIST baselines are identified in POINTS.csv.',ha='center',fontsize=9)
        fig.tight_layout(rect=(0,.06,1,.95));fig.savefig(OUT/f'{ds}_QPS_RECALL.png',dpi=180);plt.close(fig)
    ab=[]
    by={(r['dataset'],r['partition'],r.get('top_c'),r.get('R')):r for r in points if r['method']=='ours' and r['batch']==10000 and r['tau']==data_spec(r['dataset'])[1][0]}
    for (ds,partition,tc,r),v in by.items():
        if partition!='cuvs':continue
        a=by[(ds,'spherical',tc,r)]
        ba=next(b for b in builds if b['job']==a['source_job']);bb=next(b for b in builds if b['job']==v['source_job'])
        ab.append(dict(dataset=ds,batch=10000,tau=v['tau'],top_c=int(tc),R=int(r),local_k=LK[ds],spherical_recall=a['duplicate_recall'],cuvs_recall=v['duplicate_recall'],delta_recall_pp=(a['duplicate_recall']-v['duplicate_recall'])*100,spherical_qps=a['qps'],cuvs_qps=v['qps'],qps_ratio=a['qps']/v['qps'],spherical_partition_s=ba['partition_s'],cuvs_partition_s=bb['partition_s'],spherical_source=a['source_file'],cuvs_source=v['source_file']))
    csv_write(OUT/'PARTITION_ABLATION.csv',ab)
    targets=[]
    for ds in ['LAION','COHERE','GIST']:
        batches,taus=data_spec(ds)
        for batch in batches:
            for tau in taus:
                for recall in [.95,.98]:
                    row=dict(dataset=ds,batch=batch,tau=tau,recall_target=recall)
                    for method in names:
                        eligible=[r for r in groups.get((ds,batch,tau,method),[]) if r['duplicate_recall']>=recall]
                        best=max(eligible,key=lambda r:r['qps']) if eligible else None
                        row[method+'_qps']=None if best is None else best['qps'];row[method+'_recall']=None if best is None else best['duplicate_recall']
                        row[method+'_config']=None if best is None else best['configuration']
                    for method in ['nemo','semhash']:
                        row['speedup_vs_'+method]=row['ours_qps']/row[method+'_qps'] if row['ours_qps'] is not None and row[method+'_qps'] is not None else None
                    targets.append(row)
    csv_write(OUT/'TARGET_COMPARISON.csv',targets)
    fmt=lambda x:('未达标' if complete else '未达标 / 未完成') if x is None else f'{x:,.2f}'
    complete=all((OUT/'runs'/name/'RESULT.json').exists() for name,_ in __import__('baseline.e2e_dedup_v3.queue',fromlist=['jobs']).jobs())
    lines=['# P2-B 大批量端到端语义去重', '',f'状态：{"测量完成；交付审计结果见 AUDIT.json" if complete else "运行中：以下仅包含已完成进程的原始观测，不是最终结论"}。','',
      '计时：主存 FP32 query → 主存去重标记、保留 IDs、见证向量，包含传输和原始向量 FP64 余弦复核。固定底库，不做 Q–Q 去重；预计算 embedding，不含模型推理。每点正反序各 2 次预热 + 5 次正式，10 次中位数/IQR。',
      'Ours 使用冻结 P1 位宽、R 扫描与同一 L2 路由；新增球面分区上的 PCA/量化仅使用底库。三方法具体协议见 baseline/e2e_dedup_v3/PROTOCOL.md。','',
      '加速比衡量这三套完整去重流程：SemHash 使用官方 CPU USearch；NeMo 保留原官方簇内 pairwise 路径，包括 S–S 计算，尤其小 K 时开销很大。表中比值不能单独归因为量化、Tensor Core 或球面分区收益；分区贡献仅依据任务 3 的同核同预算消融。','',
      '|数据集|底库行数|维度|Ours v3 三段存储|','|---|---:|---:|---|',
      '|LAION|990,448|512|128D 10-bit + 128D 8-bit + 256D 7-bit|',
      '|Cohere Wikipedia|1,000,000|768|192D FP16 + 192D 8-bit + 384D 4-bit|',
      '|GIST|1,000,000|960|160D FP16 + 448D 8-bit + 352D 4-bit|','',
      '## Cohere 阈值', '',
      '对全部 10K×1M=100 亿对进行 FP64 归一化内积扫描，统计所有超阈值对；不以 Top-100 代替全库。τ=0.925：2,148/10,000=21.48%，6,940 对；τ=0.95：470/10,000=4.70%，733 对。分别接近归档 LAION τ=.90 的22.38%与 GIST τ=.95 的5.50%；阈值在方法测速前锁定，不按方法效果选取。完整扫描含 Q1000 前缀见 preflight/COHERE_THRESHOLDS.csv。','',
      '## 达标点比较', '',
      '每个门槛直接选 recall≥门槛的最快真实观测点；无插值。未达门槛保留空值，不外推加速比。', '',
      '|数据集|Q|τ|召回门槛|Ours QPS|NeMo QPS|SemHash QPS|vs NeMo|vs SemHash|','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in targets:lines.append('|'+ '|'.join([r['dataset'],str(r['batch']),str(r['tau']),str(r['recall_target']),*[fmt(r[k]) for k in ['ours_qps','nemo_qps','semhash_qps','speedup_vs_nemo','speedup_vs_semhash']]])+'|')
    lines+=['','## 显存与建库','',
        'BUILD_COMPARISON.csv 逐索引列出建库时间。Ours index_resident_mib 按 GPU storage 指针去重；resident_gpu_mib 另外包含精确复核所需的原始 FP32 底库。因此完整去重显存不等于 P1 压缩索引显存。SemHash 是 CPU USearch（BF16 原生图向量 + FP32 复核向量），0 GPU 显存不代表零存储。NeMo 的 CPU 底库/簇副本与 GPU 质心分列；临时查询峰值不属于常驻。CPU 字节列为已记账原生索引与向量缓冲，不包含 Python/Ray 进程开销。','',
        '|数据集|Ours 压缩索引 MiB|Ours 完整去重 GPU MiB|Ours 建库秒|','|---|---:|---:|---:|']
    for b in builds:
        if b['method']=='ours' and b['partition']=='spherical':lines.append(f"|{b['dataset']}|{b['index_resident_mib']:.2f}|{b['resident_gpu_mib']:.2f}|{b['build_s']:.2f}|")
    lines+=['','|数据集|基线 / 来源|常驻 GPU MiB|已记账 CPU MiB|构建秒|','|---|---|---:|---:|---:|']
    def interval(values):
        lo,hi=min(values),max(values)
        return f'{lo:.2f}' if lo==hi else f'{lo:.2f}–{hi:.2f}'
    for ds in ['LAION','COHERE','GIST']:
        for method in ['nemo','semhash']:
            for source in ['archived','measured']:
                rows=[b for b in builds if b['dataset']==ds and b['method']==method and b['source']==source]
                if rows:lines.append('|'+ '|'.join([ds,names[method]+' / '+source,*[interval([b[key] for b in rows]) for key in ['resident_gpu_mib','resident_cpu_accounted_mib','build_s']]])+'|')
    lines+=['','NeMo 范围跨不同 K 的索引，属于配置差异，不是重复实验标准差；每个配置只做一次完整新建。表中常驻 GPU 不包括查询临时工作区，CPU 记账范围不等于进程 RSS。']
    lines+=['','## GIST SemHash 补测','',
        '历史图索引未保存。经用户确认，按原构建参数重建并保存一份 USearch 图，在同图上跑原64点和新增9点；历史点仍保留 archived 标记。下列补测前后只比较同一新图，主图则合并真实归档与新测点取严格 Pareto。']
    historical=[r for r in points if r['dataset']=='GIST' and r['method']=='semhash' and r['tau']==.95 and r['source']=='archived']
    if historical:lines.append(f"- 归档旧图最高召回：{max(r['duplicate_recall'] for r in historical):.6f}。它与本次重建图的差值不能归因于扩展搜索预算；预算贡献以同图原网格与扩展网格为准。")
    for family in ['original','extended']:
        subset=[r for r in points if r['dataset']=='GIST' and r['method']=='semhash' and r['source']=='measured' and r.get('grid_family')==family]
        if subset:lines.append(f"- {family} 网格最高去重召回：{max(r['duplicate_recall'] for r in subset):.6f}（{len(subset)} 点）。")
    for target in [.95,.98]:
        new=[r for r in points if r['dataset']=='GIST' and r['method']=='semhash' and r['source']=='measured']
        old=[r for r in new if r.get('grid_family')=='original']
        values=[max([r['qps'] for r in rr if r['duplicate_recall']>=target],default=None) for rr in [old,new]]
        lines.append(f'- 同图 recall≥{target:.2f}：原网格 QPS={fmt(values[0])}；加入扩展点后 QPS={fmt(values[1])}。')
    lines+=['','## 分区消融','',
        '仅更换分区：相同位宽、quantizer、CUDA 查询内核和 L2 选簇，同 top_c/R/local_k；每种分区重新拟合底库残差 PCA。cuVS 使用与原生 IVF-RaBitQ 一致的公共采样/fit/predict 默认路径，做 FP64 L2 分配核验，保存新分区哈希并在整个网格固定复用。分区时间和查询对应同一次新建分区，不把新分区称为历史缓存。分区时间不含量化；球面计时包含其初始列表组织，具体分项保存在 BUILD.json；两组训练算法/采样规模按各自默认方案，不能解释为相同训练计算预算。见 PARTITION_ABLATION.csv 全部同预算配对。',
        '最初要求重建哈希等于历史缓存的检查失败，且未产生该次正式 QPS。进一步诊断显示原生 cuVS 两次构建本身不同：以 Hungarian 对齐簇编号后，LAION 仍有491,281条标签不同，匹配中心平均L2距离0.16774。这里只记录不可逐字节复现的现象，未确定随机性/数值差异的底层来源；不将簇编号变化直接解释为质量损失。证据见 setup/PARTITION_DIAGNOSTIC.json 与 PARTITION_ALIGNED_DIAGNOSTIC.json，失败尝试保留于 attempts/。']
    for ds in ['LAION','COHERE']:
        rr=[r for r in ab if r['dataset']==ds]
        if rr:lines.append(f"- {ds}：{len(rr)} 个同预算点；球面−cuVS 去重召回差范围 {min(r['delta_recall_pp'] for r in rr):.3f} 至 {max(r['delta_recall_pp'] for r in rr):.3f} pp；QPS 比范围 {min(r['qps_ratio'] for r in rr):.3f}–{max(r['qps_ratio'] for r in rr):.3f}。")
    if len(ab)==105:
        lines+=['', '|数据集|top_c / R|球面召回|cuVS召回|差值 pp|球面/cuVS QPS|','|---|---|---:|---:|---:|---:|']
        for r in ab:
            if r['R']==32 and r['top_c'] in [2,4,8]:lines.append(f"|{r['dataset']}|{r['top_c']} / 32|{r['spherical_recall']:.5f}|{r['cuvs_recall']:.5f}|{r['delta_recall_pp']:+.3f}|{r['qps_ratio']:.3f}×|")
        lines+=['',
          '本次结论：LAION 未观察到球面分区的一致召回优势；Cohere 在小 top_c 下有召回收益，例如 top_c=4/R=32 从0.94879提高到0.95484，跨过0.95门槛。同预算QPS没有一致提高，因此两种数据集的整体端到端加速不能主要归因于更换球面分区。',
          '分区构建时间：LAION 球面/cuVS 为4.35/1.03秒，Cohere 为6.07/1.45秒；本次 cuVS 默认路径更快。这里每组只有一次新建分区，没有多seed统计；两组顺序运行而非交错计时，较小QPS差异不宜单独解释成确定的分区架构收益。']
    lines+=['','## 来源与限制','',
      'LAION/GIST NeMo 与指定 SemHash 结果来自历史 presentation/POINTS.csv，保留文件 SHA 和来源；archive/ 保存实际引用的 CSV、RAW.csv 与 BUILD.json 字节副本。交付审计独立从历史 RAW.csv 复算每个复用点的10次中位数、IQR、QPS与质量指标，见 ARCHIVE_AUDIT.json；未修改历史目录。POINTS.csv 每行是一个完整配置的10次观测聚合，逐次新计时保存在 runs/*/RAW.csv。归档基线与当前测量跨时间，未声称同日交错控制。GIST 归档 NeMo 缺失任务保持历史状态，不用合成点填补。完整新测网格的内存预检跳过和失败必须在审计中披露。','',
      '图：LAION_QPS_RECALL.png、COHERE_QPS_RECALL.png、GIST_QPS_RECALL.png。仅 PNG，x∈[.90,1.00]，y 为对数 QPS。每方法同一严格支配规则，只连接真实 Pareto 点；等坐标去重仅影响绘图，POINTS.csv 保留全部点。','']
    skips=[dict(job=p.parent.name,**s) for p in (OUT/'runs').glob('*/RESULT.json') for s in json.loads(p.read_text()).get('skips',[])]
    if skips:
        lines+=['## 内存预检跳过','',f'共 {len(skips)} 个方向/配置未计时；详细原因见 SKIPPED_POINTS.csv。未将其计为已测数据，也未外推曲线。','']
        csv_write(OUT/'SKIPPED_POINTS.csv',skips)
    recoveries=list((OUT/'attempts').glob('*/RECOVERY.json'))
    if recoveries:
        lines+=['## 中断与恢复审计','', '构建期间的检查失败或资源冲突记录保留在 attempts/ 与 GPU_MONITOR.jsonl；下列尝试未产生正式计时数据。完成进程的全部监控样本仍须满足独占要求，不能排除正式测速中的重叠样本。','']
        for path in recoveries:
            r=json.loads(path.read_text())
            lines.append(f"- {r['job']}，旧 worker PID {r['worker_pid']}：{r['reason']}；正式观测数 {r['formal_observations']}。仅从未完成项重新构建，已完成数据不重跑。")
    (OUT/'REPORT.md').write_text('\n'.join(lines))

if __name__=='__main__':main()
