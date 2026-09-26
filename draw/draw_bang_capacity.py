"""Plot and summarize BANG's expanded 2L parent-capacity follow-up."""
from pathlib import Path
import json, statistics
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'V100/anns_bang_capacity'
COLORS={'Ours':'tab:blue','CAGRA':'tab:orange','GGNN':'tab:green','BANG-2L':'tab:red'}

def rows(d):
    if 'methods' in d:return d['methods']['cuda_cached_fused']['measurements']
    return d['measurements']
def build(d):
    if 'methods' in d:return statistics.mean(x['seconds'] for x in d['methods']['cuda_cached_fused']['builds'])
    return statistics.mean(x['seconds'] for x in d['builds'])
def src(name,method):
    if method=='BANG-2L':return json.loads((OUT/f'{name}.json').read_text())
    if method=='Ours':return json.loads((ROOT/f'V100/index_build_optimization/20260922/{name}.json').read_text())
    p=ROOT/(f'V100/anns_confirmed/LAION/run_20260914_recovery/{method.lower()}.json' if name=='LAION' else f'V100/anns_confirmed/{name}/{method.lower()}_repeat.json')
    return json.loads(p.read_text())
def pareto(ps):
    out=[];best=-1
    for p in sorted(ps,key=lambda z:(z['recall_at_10'],z['qps']),reverse=True):
        if p.get('valid',True) and p['qps']>best:out.append(p);best=p['qps']
    return list(reversed(out))
def main(plots_only=False):
    methods=('Ours','CAGRA','GGNN','BANG-2L'); datasets=('T2I','LAION')
    fig,axes=plt.subplots(2,2,figsize=(13,9))
    for i,name in enumerate(datasets):
        for j,batch in enumerate((1000,10000)):
            ax=axes[i,j]; ys=[]
            for m in methods:
                ps=pareto([p for p in rows(src(name,m)) if p['batch_size']==batch])
                if not ps:continue
                ax.plot([p['recall_at_10'] for p in ps],[p['qps']/1000 for p in ps],'-o',label=m,color=COLORS[m],markersize=3)
                ys.extend(p['qps']/1000 for p in ps if .85<=p['recall_at_10']<=.999)
            ax.set(xlabel='recall@10',ylabel='QPS',title=f'{name} 1M, batch={batch}',xlim=(.85,.999))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{x:g}k'))
            if ys:ax.set_ylim(0,max(ys)*1.1)
            ax.grid(alpha=.25);ax.legend()
    fig.suptitle('BANG parent capacity follow-up: MAX_PARENTS_PERQUERY=2L',fontsize=12);fig.tight_layout();fig.savefig(OUT/'QPS_RECALL_CAPACITY.png',dpi=180);fig.savefig(OUT/'QPS_RECALL_CAPACITY_FIXED.png',dpi=180);plt.close(fig)
    if plots_only: return
    lines=['# BANG 候选容量扩展复测','',
      '正式评测中缺失的高 L 点并非显存不足。常驻适配器沿用了上游 `MAX_PARENTS_PERQUERY=L+120`，当图遍历需要更多迭代时主动返回 `Upstream candidate capacity exceeded; result rejected`。上游源码注释建议不确定时使用 `2*L`。本复测将该容量改为 `2L`，GPU kernel 和搜索 L 网格不变。','',
      '复测每个数据集只重建一次索引，构建时间单独记录，不与正式三次 build 均值混合；查询仍为独立 query、cosine GT、batch=1000/10000、原 L 网格和原计时边界。','',
      '|数据集|扩容重建时间(s)|成功点|失败点|最高Recall(B1000/B10000)|','|---|---:|---:|---:|---:|']
    for n in datasets:
        d=src(n,'BANG-2L');rs=d['measurements'];lines.append(f'|{n}|{d["build"]["seconds"]:.3f}|{len(rs)}|{len(d["failures"])}|{max(p["recall_at_10"] for p in rs if p["batch_size"]==1000):.5f} / {max(p["recall_at_10"] for p in rs if p["batch_size"]==10000):.5f}|')
    import csv
    target_rows=[]
    for n in datasets:
        d=src(n,'BANG-2L')
        for batch in (1000,10000):
            for target in (.85,.90,.95,.97,.99):
                c=[x for x in d['measurements'] if x['batch_size']==batch and x['recall_at_10']>=target]
                q=max(c,key=lambda x:x['qps']) if c else None
                target_rows.append(dict(dataset=n,batch=batch,target=target,qps=q['qps'] if q else None,actual_recall=q['recall_at_10'] if q else None))
    with (OUT/'RECALL_TARGETS.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=target_rows[0].keys(),lineterminator='\n');w.writeheader();w.writerows(target_rows)
    lines += ['', '|数据集|Batch|目标Recall|BANG-2L QPS (实际Recall)|','|---|---:|---:|---:|']
    for r in target_rows:
        value=f'{r["qps"]:,.0f} ({r["actual_recall"]:.5f})' if r['qps'] is not None else '—'
        lines.append(f'|{r["dataset"]}|{r["batch"]}|{r["target"]:.2f}|{value}|')
    lines += ['', '## 结论','', '- T2I 扩容后高 L 查询全部可运行，batch=10000 的最高 Recall 从正式版 .95305 提升到 .99551；仍有低 L 点因 2L 仍不足而失败。','- LAION 扩容结果保存在同目录 JSON；若仍有低 L 失败，原因是图遍历需要超过 2L 次迭代，后续可在确认后继续增加容量，但需同步评估线程数上限（CUDA 单 block 不能超过 1024 threads）和显存。','- `QPS_RECALL_CAPACITY.png` 只绘制有效点的 Pareto 前沿，不补画失败点；原始计时和失败原因完整保留。']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(); parser.add_argument('--plots-only',action='store_true')
    main(plots_only=parser.parse_args().plots_only)
