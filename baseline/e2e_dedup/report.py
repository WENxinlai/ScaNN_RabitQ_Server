"""Only traceable raw measured CSV -> strict per-method frontier -> PNG."""
import collections
import json
import numpy as np
from .common import OUT,DATA,csv_write,dump
from .metrics import load_raw_csv,pareto_frontier


def main():
    sources=[];groups=collections.defaultdict(list);builds=[]
    for path in sorted((OUT/'runs').glob('*/RAW.csv')):
        if (path.parent/'INVALID_RESOURCE_OVERLAP.json').exists():continue
        if path.parent.name.endswith('_semhash'):
            build=json.loads((path.parent/'BUILD.json').read_text())
            assert build.get('record_exact_matching') is False, 'Do not mix record-exact SemHash into skip-exact main curves'
        rows,src=load_raw_csv(path,OUT/'runs');sources.append(src)
        for r in rows:groups[(r['dataset'],r['method'],int(r['batch']),float(r['tau']),r['configuration'])].append(r)
    points=[]
    for (ds,method,b,tau,cid),rr in groups.items():
        # A partial direction never masquerades as a complete formal point.
        if len(rr)!=10 or {r['direction'] for r in rr}!={'forward','reverse'}:continue
        assert len({r['flags_sha256'] for r in rr})==1
        tt=np.array([float(r['seconds']) for r in rr]);r=rr[0]
        job=f'{ds}_{method}'+(f"_k{r['clusters']}" if method=='nemo' else '')
        build=json.loads((OUT/'runs'/job/'BUILD.json').read_text())
        points.append(dict(dataset=ds,method=method,batch=b,tau=tau,configuration=cid,
            duplicate_recall=float(r['duplicate_recall']) if r['duplicate_recall'] else None,
            precision=float(r['precision']) if r['precision'] else None,
            f1=float(r['f1']) if r['f1'] else None,agreement=float(r['agreement']),
            median_s=float(np.median(tt)),q1_s=float(np.quantile(tt,.25)),q3_s=float(np.quantile(tt,.75)),qps=b/float(np.median(tt)),
            build_s=build['build_s'],one_shot_total_s=build['build_s']+float(np.median(tt))))
    for path in sorted((OUT/'runs').glob('*/BUILD.json')):
        job=path.parent.name;s=json.loads(path.read_text())
        builds.append(dict(job=job,build_s=s['build_s'],resident_gpu_bytes=s.get('resident_gpu_bytes',s.get('centroid_gpu_bytes')),
            memory_note='GPU originals included for own methods; native CPU copies listed in BUILD.json'))
    csv_write(OUT/'POINTS.csv',points);csv_write(OUT/'BUILD_COMPARISON.csv',builds);dump(OUT/'SOURCES.json',sources)
    if points:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from baseline.stpq.plot_style import line_kwargs
        names=['ours','original','nemo','semhash']
        plot_out=OUT/'presentation';plot_out.mkdir(exist_ok=True)
        csv_write(plot_out/'POINTS.csv',points);dump(plot_out/'SOURCES.json',sources)
        for ds,cfg in DATA.items():
            if not any(r['dataset']==ds for r in points):continue
            fig,axes=plt.subplots(len(cfg['taus']),len(cfg['batches']),figsize=(5*len(cfg['batches']),4*len(cfg['taus'])),squeeze=False)
            for i,tau in enumerate(cfg['taus']):
                for j,b in enumerate(cfg['batches']):
                    ax=axes[i,j]
                    for method in names:
                        rr=[r for r in points if (r['dataset'],r['method'],r['batch'],r['tau'])==(ds,method,b,tau)]
                        pp=pareto_frontier(rr)
                        if pp:ax.plot([r['duplicate_recall'] for r in pp],[r['qps'] for r in pp],**line_kwargs(method,dataset=ds))
                    ax.set(xlim=(.90,1.001),yscale='log',xlabel='Query-level duplicate recall',ylabel='QPS',title=f'{ds} | Q={b:,} | tau={tau}')
                    ax.grid(True,which='both',alpha=.2)
            handles,labels=[],[]
            for ax in axes.flat:
                hh,ll=ax.get_legend_handles_labels()
                for h,l in zip(hh,ll):
                    if l not in labels:handles.append(h);labels.append(l)
            fig.legend(handles,labels,loc='upper center',ncol=2,fontsize=9)
            fig.text(.5,.008,'Pareto frontier over raw measured points; no smoothing',ha='center',fontsize=10)
            fig.tight_layout(rect=(0,.035,1,.90));fig.savefig(plot_out/f'{ds}_QPS_RECALL.png',dpi=180);plt.close(fig)
    lines=['# W3 同模态静态跨集合去重','',
        '固定历史库S，独立Q只检测相对于S的重复；不插入Q、不做Q–Q去重。主计时为主存FP32 query到主存去重标记及保留ID，含精确余弦核验和传输。',
        '以下只统计正反序各5次均已完成的配置。完整队列状态见QUEUE_STATUS.json。',
        f'\n当前完整配置数：{len(points)}。原始逐次结果：runs/*/RAW.csv；逐查询判定：runs/*/*_DECISIONS.csv.gz；来源哈希：SOURCES.json。','',
        '|数据集|Q|tau|方法|duplicate recall≥0.95的最快实测QPS|实际recall|','|---|---:|---:|---|---:|---:|']
    for ds,cfg in DATA.items():
        for b in cfg['batches']:
            for tau in cfg['taus']:
                for method in ['ours','original','semhash','nemo']:
                    rr=[r for r in points if (r['dataset'],r['batch'],r['tau'],r['method'])==(ds,b,tau,method) and r['duplicate_recall'] is not None and r['duplicate_recall']>=.95]
                    if rr:
                        r=max(rr,key=lambda x:x['qps']);lines.append(f"|{ds}|{b}|{tau}|{method}|{r['qps']:.1f}|{r['duplicate_recall']:.6f}|")
    lines+=['','索引准备单独计时且每索引仅一次，见BUILD_COMPARISON.csv与各BUILD.json；一次性任务总耗时为build_s+对应median_s。','常驻量包含自有方法用于精确核验的FP32原向量；NeMo分区与SemHash原向量常驻CPU，不将CPU存储误计成GPU索引。','NeMo为已审计的固定S跨集合适配，保留官方簇内全pairwise路径（含S–S计算）。低K可能很慢，保留真实结果和失败记录。','SemHash跳过记录完全匹配，保留原生1000候选扩展、候选精确余弦复算与输出整理；k_init是首次请求数，不是全程候选上限。旧含完全匹配结果保留在attempts/with_record_exact_20261207，不进入主图。','GIST零向量cosine规定为0；NeMo聚类排除零向量再映射回原ID，对正阈值重复判定等价。','未使用V100/polished；所有方法统一严格Pareto筛选，直线连点，不平滑、不外推。']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':main()
