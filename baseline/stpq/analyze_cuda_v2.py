"""Aggregate all completed forward/reverse measurements; no interpolation."""
import csv, json, re
from pathlib import Path
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'V100/stpq/cuda_v2'

def write(name,rows):
    if not rows:return
    with (OUT/name).open('w') as f:
        w=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)),lineterminator='\n');w.writeheader();w.writerows(rows)

def family(m):
    return m.split('_')[0] if m.startswith(('v1_','v2_','unfused_')) else m

def run():
    raw=[];groups=defaultdict(list)
    for ds in ('SIFT','GIST','LAION'):
        p=OUT/ds/'POINTS.csv'
        if not p.exists():continue
        for row in csv.DictReader(p.open()):
            for k in ('batch','top_c'):row[k]=int(row[k])
            for k in ('time_s','qps','recall','trial0_s','trial1_s','trial2_s'):row[k]=float(row[k])
            raw.append(row);groups[(ds,row['batch'],row['method'],row['top_c'])].append(row)
    write('ALL_RAW_POINTS.csv',raw)
    points=[]
    for (ds,b,m,tc),rs in groups.items():
        if len(rs)!=2 or {r['direction'] for r in rs}!={'forward','reverse'}:continue
        assert rs[0]['recall']==rs[1]['recall']
        t=np.mean([r['time_s'] for r in rs]);gap=max(r['time_s'] for r in rs)/min(r['time_s'] for r in rs)-1
        points.append(dict(dataset=ds,batch=b,method=m,top_c=tc,recall=rs[0]['recall'],time_s=t,qps=b/t,order_gap=gap,
                           forward_qps=next(r['qps'] for r in rs if r['direction']=='forward'),reverse_qps=next(r['qps'] for r in rs if r['direction']=='reverse')))
    write('ALL_POINTS.csv',points)
    paired=[];lookup={(r['dataset'],r['batch'],r['method'],r['top_c']):r for r in points}
    for p in points:
        if not p['method'].startswith('v2_'):continue
        u=lookup[(p['dataset'],p['batch'],p['method'].replace('v2_','unfused_'),p['top_c'])]
        assert p['recall']==u['recall']
        paired.append(dict(dataset=p['dataset'],batch=p['batch'],method=p['method'],top_c=p['top_c'],recall=p['recall'],unfused_ms=u['time_s']*1000,fused_ms=p['time_s']*1000,speedup=u['time_s']/p['time_s']))
    write('FUSION_PAIRS.csv',paired)
    targets=[];selection={}
    for ds,b in dict.fromkeys((p['dataset'],p['batch']) for p in points):
        target=.9 if ds=='GIST' else .95
        for fam in ('fp16','fp16_tiled','rabitq','v1','v2'):
            valid=[p for p in points if p['dataset']==ds and p['batch']==b and family(p['method'])==fam and p['recall']>=target]
            if not valid:continue
            best=min(valid,key=lambda p:p['time_s']);selection[(ds,b,fam)]=best
            targets.append(dict(**best,target_recall=target,family=fam))
    write('TARGET_POINTS.csv',targets)
    fig,axes=plt.subplots(3,2,figsize=(14,15))
    for row,ds in enumerate(('SIFT','GIST','LAION')):
        for col,b in enumerate((1000,10000)):
            ax=axes[row,col]
            if ds=='GIST' and b==10000:ax.axis('off');continue
            for fam,label,color,marker in [('fp16','Full FP16','#0072b2','o'),('fp16_tiled','Full FP16 (K-tiled)','#009e73','s'),('rabitq','RaBitQ','#e69f00','^'),('v1','Decoupled CUDA v1','#cc79a7','d'),('v2','Decoupled CUDA v2','#d55e00','v')]:
                best=selection.get((ds,b,fam))
                if best is None:continue
                rows=sorted([p for p in points if p['dataset']==ds and p['batch']==b and p['method']==best['method']],key=lambda p:p['top_c'])
                ax.plot([p['recall'] for p in rows],[p['qps'] for p in rows],label=label,color=color,marker=marker,mfc='white')
            ax.set(xlim=(.85,1),yscale='log',xlabel='recall@10',ylabel='QPS',title=f'{ds} {"990,448" if ds=="LAION" else "1M"}, batch={b}')
            ax.set_xticks([.85,.9,.95,1]);ax.grid(alpha=.2,which='both');ax.legend(fontsize=9)
    fig.suptitle('Fixed partition; GPU-resident query timing\nEach curve uses one fixed LOCAL_K/R, selected at target recall',fontsize=13)
    fig.tight_layout(rect=(0,0,1,.96));fig.savefig(OUT/'QPS_RECALL.png',dpi=160);plt.close(fig)
    memory=[];preparation=[]
    for ds in ('SIFT','GIST','LAION'):
        if not (OUT/ds/'CONTROL_INDEX.json').exists():continue
        controls=json.loads((OUT/ds/'CONTROL_INDEX.json').read_text());idx=json.loads((OUT/ds/'INDEX.json').read_text())
        for m,v in list(controls.items())+[('decoupled',idx)]:
            memory.append(dict(dataset=ds,method=m,resident_bytes=v['total_resident_bytes'],resident_MiB=v['total_resident_bytes']/2**20))
        old=json.loads((ROOT/'V100/stpq/cuda_v1'/ds/'INDEX.json').read_text()) if ds!='LAION' else idx
        preparation.append(dict(dataset=ds,fp16_prepare_s=controls['fp16']['preparation_s'],rabitq_prepare_s=controls['rabitq']['preparation_s'],
                                decoupled_fresh_observation_s=old['preparation']['total_s'],decoupled_observation_source='v1' if ds!='LAION' else 'v2',
                                decoupled_cache_load_s=idx['preparation'].get('cache_load_s',''),
                                partition_prepare_s=json.loads((OUT/ds/'PREPARE.json').read_text())['partition_preparation_s'] if ds=='LAION' else 'reused fixed partition'))
    write('RESIDENT_MEMORY.csv',memory)
    write('PREPARATION.csv',preparation)
    stage_rows=[]
    for ds,b in dict.fromkeys((p['dataset'],p['batch']) for p in points):
        path=OUT/ds/'STAGES.csv'
        if not path.exists():continue
        source=list(csv.DictReader(path.open()))
        for fam in ('v1','unfused','v2'):
            pick=selection.get((ds,b,'v2' if fam=='unfused' else fam))
            if not pick:continue
            pick=pick.copy()
            if fam=='unfused':pick['method']=pick['method'].replace('v2_','unfused_')
            for rr in source:
                if int(rr['batch'])!=b or int(rr['top_c'])!=64 or rr['method']!=pick['method']:continue
                parts={k:float(rr.get(k) or 0) for k in ('preprocess','coarse','routing','stage1','merge','stage2','merge_rerank')}
                total=sum(parts.values())
                stage_rows.append(dict(dataset=ds,batch=b,method=pick['method'],top_c=64,total_event_ms=total,**parts,stage1_percent=100*parts['stage1']/total,
                                      merge_rerank_percent=100*(parts['merge']+parts['stage2']+parts['merge_rerank'])/total))
    write('STAGE_BREAKDOWN.csv',stage_rows)
    if stage_rows:
        fig,ax=plt.subplots(figsize=(13,5));bottom=np.zeros(len(stage_rows))
        for key,label,color in [('preprocess','Preprocess','#56b4e9'),('coarse','Coarse selection','#e69f00'),('routing','Routing','#009e73'),('stage1','Stage 1','#0072b2'),('merge','Merge','#cc79a7'),('stage2','Stage 2','#d55e00'),('merge_rerank','Fused merge + rerank','#f0e442')]:
            vals=[r[key] for r in stage_rows];ax.bar(range(len(vals)),vals,bottom=bottom,label=label,color=color);bottom+=vals
        ax.set_xticks(range(len(stage_rows)),[f"{r['dataset']}\nb{r['batch']}\n{r['method']}" for r in stage_rows],fontsize=8)
        ax.set_ylabel('Independent CUDA event time (ms)');ax.set_title('top_c=64; diagnostic run, separate from formal QPS');ax.legend(ncol=4,fontsize=8)
        fig.tight_layout();fig.savefig(OUT/'STAGE_BREAKDOWN.png',dpi=160);plt.close(fig)
    resources=[];log=(OUT/'COMPILE_TEST.log').read_text()
    for m in re.finditer(r'Function properties for (\S+)\n\s*(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads\nptxas info\s*: Used (\d+) registers([^\n]*)',log):
        name,stack,stores,loads,regs,extra=m.groups()
        resources.append(dict(symbol=name,registers=int(regs),stack_bytes=int(stack),spill_store_bytes=int(stores),spill_load_bytes=int(loads),extra=extra.strip()))
    write('CUDA_RESOURCES.csv',resources)
    completed=all((OUT/ds/'PROGRESS.json').exists() and json.loads((OUT/ds/'PROGRESS.json').read_text()).get('state')=='complete' for ds in ('SIFT','GIST','LAION'))
    (OUT/'SUMMARY.json').write_text(json.dumps(dict(complete=completed,raw_points=len(raw),aggregate_points=len(points),target_points=targets,resident=memory,resources=resources),indent=2))
    lines=['# Decoupled-STPQ CUDA v2','',f'状态：{"全部正式网格完成" if completed else "运行中，仅为部分结果"}。原始记录 {len(raw)}，正反序聚合点 {len(points)}。','',
           '查询从 GPU FP32 query 开始，包含预处理、选簇、任务准备、动态分配、扫描、归并和精排，到 GPU Top-10；预热2次、3×3同步wall-clock，正反序各一次。表中QPS以两轮平均时间计算。',
           'SIFT/GIST固定既有分区；LAION为990,448 base＋10,000独立image query，新分区和PCA只接触base。各方法在同一份分区上比较。',
           '','**本轮结论：** SIFT v2仍未超过FP16，128D走FP16回退；GIST对调优后FP16仍有明显收益；LAION同模态独立10K查询验证了高维路线的收益。v2相对v1的进一步提升主要来自归并与精排融合，SIFT另包含LOCAL_K/R的改变。具体倍数以下表为准。' if completed else '',
           '','## 达到目标召回率的最快实测点','',
           'SIFT/LAION目标≥0.95，GIST≥0.90。每个方法在确认网格内选最快达标点，实际Recall不完全相等；曲线固定该点的LOCAL_K/R后展示全部top_c。',
           '','| 数据集 | batch | 方法/配置 | top_c | Recall@10 | QPS | 正反序耗时差 |','|---|---:|---|---:|---:|---:|---:|']
    for t in targets:lines.append(f"|{t['dataset']}|{t['batch']}|{t['method']}|{t['top_c']}|{t['recall']:.5f}|{t['qps']:,.0f}|{100*t['order_gap']:.1f}%|")
    lines+=['','## 相对FP16与v1的收益','', '|数据集|batch|FP16对照|v2 / FP16|v2 / v1|','|---|---:|---|---:|---:|']
    for ds,b in dict.fromkeys((p['dataset'],p['batch']) for p in points):
        f=selection.get((ds,b,'fp16_tiled' if ds=='GIST' else 'fp16'));v=selection.get((ds,b,'v2'));old=selection.get((ds,b,'v1'))
        if f and v and old:lines.append(f"|{ds}|{b}|{f['method']}|{v['qps']/f['qps']:.3f}×|{v['qps']/old['qps']:.3f}×|")
    if (OUT/'RECHECK.csv').exists():
        checks=defaultdict(list)
        for rr in csv.DictReader((OUT/'RECHECK.csv').open()):checks[(rr['dataset'],int(rr['batch']),rr['method'],int(rr['top_c']))].append(rr)
        audit=[]
        for t in targets:
            rs=checks.get((t['dataset'],t['batch'],t['method'],t['top_c']),[])
            if len(rs)!=2:continue
            assert all(float(r['recall'])==t['recall'] for r in rs)
            times=[float(r['time_s']) for r in rs];q=t['batch']/np.mean(times)
            audit.append(dict(dataset=t['dataset'],batch=t['batch'],method=t['method'],top_c=t['top_c'],formal_qps=t['qps'],recheck_qps=q,
                              relative_change=q/t['qps']-1,order_gap=max(times)/min(times)-1))
        write('TARGET_RECHECK.csv',audit)
        lines+=['',f"目标点及波动/回退点追加反序复核共{sum(len(rs) for rs in checks.values())}条。目标点复核相对主结果最大QPS变化{100*max((abs(a['relative_change']) for a in audit),default=0):.2f}%；原始主表保留，不挑选复核最快值。详见RECHECK.csv、TARGET_RECHECK.csv。",
                '部分小预算SIFT配置的融合仍有小幅回退；共享堆顺序归并存在成本，融合收益并非对所有参数都为正。']
    lines+=['','## 融合自身的消融','', '以下保持LOCAL_K、R、top_c、候选和最终分数完全相同，比较独立归并＋精排与融合kernel。统计所有已测点，不与改变R或LOCAL_K带来的收益混合。','', '|数据集|batch|配对数|完整查询加速比中位数|min|max|','|---|---:|---:|---:|---:|---:|']
    for ds,b in dict.fromkeys((r['dataset'],r['batch']) for r in paired):
        vals=[r['speedup'] for r in paired if r['dataset']==ds and r['batch']==b]
        lines.append(f'|{ds}|{b}|{len(vals)}|{np.median(vals):.3f}×|{min(vals):.3f}×|{max(vals):.3f}×|')
    lines+=['','## 常驻索引存储','', '|数据集|表示|MiB|','|---|---|---:|']
    for m in memory:lines.append(f"|{m['dataset']}|{m['method']}|{m['resident_MiB']:.2f}|")
    lines+=['','## 索引准备与缓存加载（单次观察，秒）','',
            '|数据集|FP16准备|RaBitQ准备|STPQ fresh准备|fresh来源|本轮STPQ缓存加载|本轮分区|',
            '|---|---:|---:|---:|---|---:|---|']
    for p in preparation:lines.append(f"|{p['dataset']}|{p['fp16_prepare_s']:.4f}|{p['rabitq_prepare_s']:.4f}|{p['decoupled_fresh_observation_s']:.4f}|{p['decoupled_observation_source']}|{p['decoupled_cache_load_s']}|{p['partition_prepare_s']}|")
    lines+=['','STPQ fresh准备包括base-only PCA、旋转、尾码量化、按簇布局；SIFT/GIST本轮加载既有相同索引，其fresh值引用v1的准备观察。LAION新分区成本为所有表示共用，另列；读取原始数据/归一化/初始传输/GT均不属于表内准备。上述值未用于QPS。']
    lines+=['','存储按查询必需张量实际字节计算，包含编码/FP16数据、旋转、中心、偏移、原始ID和校正/scale；排除query、临时空间及池预留。v1/v2使用同一索引，融合不改变常驻量。',
            '','## 阶段时间（独立event诊断，top_c=64）','',
            '|数据集|batch|配置|Stage1 ms|归并 ms|精排 ms|融合归并精排 ms|Stage1占比|后处理占比|',
            '|---|---:|---|---:|---:|---:|---:|---:|---:|']
    for r in stage_rows:lines.append(f"|{r['dataset']}|{r['batch']}|{r['method']}|{r['stage1']:.3f}|{r['merge']:.3f}|{r['stage2']:.3f}|{r['merge_rerank']:.3f}|{r['stage1_percent']:.1f}%|{r['merge_rerank_percent']:.1f}%|")
    lines+=['','占比分母含预处理、选簇、路由与全部阶段。融合版归并/精排在同一kernel内，无法通过外围event独立拆开；用未融合控制分别报告。event观测与完整查询wall-clock存在不同的主机调度影响，不能替代正式QPS。',
            '','## 编译资源与实现','',
            '- Stage1 local12/16/32分别80/93/124寄存器，均无spill。local64为254寄存器、无spill；local128为255寄存器，有416B spill stores / 336B spill loads、192B栈。保留local128作质量对照；没有依据把local32改为共享内存选择缓冲。',
            '- 融合kernel每block处理1query，利用各簇已经有序的候选列表做shared-memory多路堆归并，再由4warps精排；shared 4096B，40寄存器，无spill。生产路径不写全局Top-R。堆归并仍含线程0顺序操作，是否有收益以实测为准。',
            '- GIST全维FP16使用query/candidate双侧Ktile64，shared 6144B；原FP16约90KiB。本轮在同数据上核对结果并对比两者，公平加速比采用调优后的FP16。',
            '','## 质量、准备成本与适用边界','',
            '- 小规模45组融合/独立实现候选、分数、ID逐位一致。百万规模各QUALITY.json提供全部真实query的同候选PyTorch tail打分与最终ID/Recall核对；GIST另有FP16_TILING_AUDIT。local12还核对v1 local16的前12项。新LAION另外抽取均匀分布的128条query，按全部扫描候选独立计算PyTorch head与精排，9组候选/最终ID/Recall均一致，见PYTORCH_FULL_AUDIT.json。',
            '- LOCAL_K截断和R限制会影响召回，不能把localR的质量用于local12/16的性能点。Stage1沿用v1矩阵运算顺序；SIFT/GIST固定PCA与v1相同。',
            '- INDEX.json记录PCA/编码准备或缓存加载；CONTROL_INDEX记录FP16/RaBitQ准备，本轮仅一次观察，未当作3次构建均值。LAION PREPARE.json另列新分区准备，全部在查询计时外。',
            '- 自适应入口cuda_v2.AdaptiveSearch：D<256直接FP16；高维需要独立校准的能量阈值，无阈值时仍走FP16。本轮不从测试集倒推谱阈值，不把谱能量视为Recall或加速的保证。',
            '- 自适应对象只保留选中表示的引用；调用方释放另一份引用后才有单表示的常驻占用。独立阈值校准尚未开展。当前v2数值通过、性能有收益的场景是GIST与LAION同模态；128D没有接纳为FP16的性能替代。',
            '- 此处是单卡V100、同模态query、固定分区/预算的实现比较；没有重新测试CAGRA或跨模态query。',
            '','## 数据文件','',
            '- ALL_RAW_POINTS.csv：每轮3组计时、正反序与全部参数；ALL_POINTS.csv：两轮平均时间和QPS。',
            '- TARGET_POINTS.csv：达标最快实测配置；FUSION_PAIRS.csv：同输入融合消融。',
            '- 各数据集STAGES.csv：独立CUDA event诊断，未用于正式QPS；QUALITY.json、MANIFEST.json保留质量与来源。',
            '- RESIDENT_MEMORY.csv、CUDA_RESOURCES.csv与COMPILE_TEST.log记录内存/资源。',
            '- QPS_RECALL.png：固定配置曲线；历史v1图片保留。']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print('complete',completed,'raw',len(raw),'aggregated',len(points))

if __name__=='__main__':run()
