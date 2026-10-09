"""LAION-only scan optimization report and QPS–recall curves."""
import csv
import hashlib
import json
from pathlib import Path
import statistics as st
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'V100/query_optimization/20261008_scan'


def frontier(rows):
    best=-1;keep=[]
    for r in sorted(rows,key=lambda x:(x['recall_at_10'],x['qps']),reverse=True):
        if r['qps']>best:keep.append(r);best=r['qps']
    return list(reversed(keep))


def main():
    first=json.loads((OUT/'LAION.json').read_text());large=json.loads((OUT/'LAION_B10000_SPLIT.json').read_text())
    assert first['status']==large['status']=='complete' and large['same_index_as_main']
    cagra_path=ROOT/'V100/anns_confirmed/LAION/run_20260914_recovery/cagra.json';cagra=json.loads(cagra_path.read_text())
    rows=[r for r in first['full'] if r['batch_size']==1000]+large['measurements']
    assert len(rows)==176
    assert all(r.get('ids_equal',True) and r.get('scores_equal',True) for r in rows)
    fig,axs=plt.subplots(1,2,figsize=(12,4.5))
    for ax,b in zip(axs,[1000,10000]):
        for label,color,marker,style,rr in [
            ('Original','#777777','x','--',[r for r in rows if r['batch_size']==b and r['variant']=='reference']),
            ('Ours','#0072B2','o','-',[r for r in rows if r['batch_size']==b and r['variant']!='reference'])]:
            rr=frontier(rr);ax.plot([r['recall_at_10'] for r in rr],[r['qps'] for r in rr],label=label,color=color,marker=marker,linestyle=style,markersize=4,markerfacecolor='white')
        ax.set(xlim=(.85,.99),ylim=(0,None),xlabel='recall@10',ylabel='QPS',title=f'LAION 1M, batch={b}')
        ax.set_ylim(0, 1.12 * max(r['qps'] for r in rows if r['batch_size']==b and .85 <= r['recall_at_10'] <= .99))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{x/1000:g}k'))
        ax.grid(True,which='both',alpha=.18);ax.legend()
    fig.suptitle('LAION query optimization: same index, identical results')
    fig.tight_layout();fig.savefig(OUT/'QPS_RECALL_BEFORE_AFTER.png',dpi=170);plt.close(fig)
    target_rows=[]
    for b in [1000,10000]:
        for target in [.9,.95,.98]:
            row=dict(batch=b,target=target)
            for method,rr in [('reference',[x for x in rows if x['variant']=='reference']),('optimized',[x for x in rows if x['variant']!='reference']),('cagra',cagra['measurements'])]:
                best=max([x for x in rr if x['batch_size']==b and x['recall_at_10']>=target],key=lambda x:x['qps'])
                row[method+'_qps']=best['qps'];row[method+'_recall']=best['recall_at_10'];row[method+'_params']=best.get('top_c',best.get('params'))
            row['speedup']=row['optimized_qps']/row['reference_qps'];target_rows.append(row)
    with (OUT/'RECALL_TARGETS.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(target_rows[0]),lineterminator='\n');w.writeheader();w.writerows(target_rows)
    lines=['# LAION 查询扫描优化：第一阶段','',
      '范围：用户确认仅LAION 1M；同卡V100 GPU0、独立query前1000/10000、cosine精确GT、k=10。三种实现分别消融，随后验证完整历史top_c。SIFT/T2I性能测试未执行。', '',
      '## 实现与正确性','',
      '- `scan_split`：把一个簇的多个64query tile交给独立block；GPU生成任务前缀和/描述表，使用有界多发射避免把任务数量回传CPU。仍扫描相同簇内全部向量，维度顺序和评分公式保持不变。',
      '- `scan_d128`：按128维装入shared，维持原16维WMMA累加顺序；LAION每block共享内存由84KiB降至24KiB，但增加query重载和同步。',
      '- `scan_split_d128`：组合上述两项。每block仍128线程、query tile64。原局部top-10及最终torch.topk保留；本轮未实现静态缓存、分桶或新的top-k算法。',
      '- 72项合成边界/同分/非默认stream测试通过；Compute Sanitizer memcheck完成相同72项测试，0 errors。1M消融与全网格逐点核对同一索引的原版和新版ID、分数完全一致。',
      '- 默认仍是reference；可通过RABITQ_QUERY_BACKEND显式选择实验后端，详见baseline/query_kernels/README.md。',
      '', '## 消融与配置选择','',
      '| batch | top_c | 仅拆query任务 | 仅D128分块 | 组合 |', '|---|---:|---:|---:|---:|']
    for b in [1000,10000]:
        for c in sorted({r['top_c'] for r in first['ablation'] if r['batch_size']==b}):
            vals=[next(r['speedup_vs_paired_reference'] for r in first['ablation'] if r['batch_size']==b and r['top_c']==c and r['variant']==v) for v in ['scan_split','scan_d128','scan_split_d128']]
            lines.append(f'| {b} | {c} | '+ ' | '.join(f'{v:.3f}×' for v in vals)+' |')
    lines+=['', '全局单配置首先选出组合版并完成两个batch全部预算；batch10000的消融实际由仅拆分版胜出，因此又验证其全部44个预算。最终建议batch1000用组合版，batch10000用仅拆分版；两轮七个索引张量SHA256完全相同，按batch选固定实现，不按单query/GT或每个top_c挑点。', '',
      '## 完整历史预算的结果','', '| batch | 配置 | 预算数 | 加速比范围 | 加速比中位数 |', '|---|---|---:|---:|---:|']
    for b in [1000,10000]:
        rr=[r for r in rows if r['batch_size']==b and r['variant']!='reference'];ss=[r['speedup_vs_paired_reference'] for r in rr]
        lines.append(f"| {b} | {rr[0]['variant']} | {len(rr)} | {min(ss):.3f}–{max(ss):.3f}× | {st.median(ss):.3f}× |")
    lines+=['', '门槛比较选Recall≥目标的最快实测点；Ours新旧输出相同。CAGRA来自历史日志，实际Recall与Ours不完全相同，不能代替同场对比。', '',
      '| batch | Recall门槛 | 原版QPS | 新版QPS | CAGRA历史QPS | 新版实际Recall | CAGRA实际Recall |', '|---|---:|---:|---:|---:|---:|---:|']
    for r in target_rows:
        lines.append(f"| {r['batch']} | {r['target']:.2f} | {r['reference_qps']/1000:.1f}k | {r['optimized_qps']/1000:.1f}k | {r['cagra_qps']/1000:.1f}k | {r['optimized_recall']:.5f} | {r['cagra_recall']:.5f} |")
    lines+=['', '## 结论与后续','',
      '扫描任务拆分已经带来可重复收益；维度分块单独使用多数情况下变慢，因此共享内存减少不能直接等价为更快。batch1000组合版更好，batch10000仅拆分更好，与分块引入的重复加载/同步成本相符；具体访存占比仍未通过硬件counter验证。',
      '本阶段保持全部候选和评分，Recall无变化；仍未达到历史CAGRA查询性能，也未提高原有约.987的Recall上限。下一步优先诊断扫描内WMMA、数据装载和局部top-10占比；随后验证更小query tile及对应任务布局，减少低密度query任务的空槽。若局部top-10占比较高，再验证保持相同同分顺序的并行选择。静态缓存对LAION预期收益有限，排在扫描优化之后。新增参数扫描及SIFT/T2I回归须确认后执行；以上是待验证方向。',
      '', '## 计时和产物边界','',
      '- 预热2次＋3组×3次；主QPS为实测cast/pad/rotation成本加完整pipeline成本，包含新GPU任务表、输出初始化、扫描、最终top-k；初始传输/GT/JIT/build排除。',
      '- 扩展预编译在计时外；本轮无新增静态索引缓存，索引准备单次日志不作为三次构建性能结果。',
      '- 主实验遇到明显波动或回退时反向顺序复测，合并两次全部计时组而非选最快组；原始记录保留。',
      '- 原始数据LAION.json保存24条消融记录和176条全网格记录；LAION_B10000_SPLIT.json保存88条大batch专用配置配对记录及相同索引指纹。',
      '- 两线图为QPS_RECALL_BEFORE_AFTER.png（Original/Ours）；新五方法图为V100/anns_five_method_summary/QPS_RECALL_5METHODS_QUERY_OPTIMIZED.png，仅LAION Ours更新，SIFT/T2I和其他方法保留历史测量。仅绘制实测Pareto曲线；CSV为RECALL_TARGETS.csv；GPU采样、正确性和内存检查日志单独归档。', '']
    (OUT/'REPORT.md').write_text('\n'.join(lines))
    (OUT/'PLOT_SOURCES.json').write_text(json.dumps({str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [OUT/'LAION.json',OUT/'LAION_B10000_SPLIT.json',cagra_path]},indent=2)+'\n')
    print('Report and PNG generated')


if __name__=='__main__':main()
