import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .common import RUN,METHODS,BUDGETS,dump,digest

LABELS={'ordinary':'KMeans (ScaNN CPU)','spherical':'Spherical (ScaNN CPU)',
        'avq':'AVQ (ScaNN CPU)','faiss_penalty':'KMeans + Faiss penalty assignment',
        'revisited':'Balanced k-Means Revisited (no swaps)'}

def main():
    allrows=[];lines=['# CPU分区质量扩展','',
        '统一FP32内积选簇；候选覆盖率与扫描量衡量分区质量。本轮不测QPS。',
        '每份新分区只训练一次；T2I普通/球面/AVQ复用历史。Faiss固定普通ScaNN中心，仅做分配后处理。',
        'Revisited使用原生iter=100/maxdiff=1，关闭交换后处理；均衡是否达标以实际簇大小为准。','',
        '|数据集|方法|状态|准备秒（单次）|最小/最大簇|','|---|---|---|---:|---|']
    completed={}
    for ds in ('T2I','SIFT'):
        completed[ds]={}
        for m in METHODS:
            bp=RUN/ds/f'{m}_build.json';rp=RUN/ds/f'{m}.json'
            b=json.loads(bp.read_text()) if bp.exists() else {}
            r=json.loads(rp.read_text()) if rp.exists() else {}
            status='质量完成' if r.get('status')=='complete' else ('分区完成' if b else '待完成')
            elapsed=b.get('total_preparation_s',b.get('preparation_s'))
            lines.append(f"|{ds}|{LABELS[m]}|{status}|{elapsed if elapsed is not None else '—'}|{str(b.get('cluster_min','—'))+'/'+str(b.get('cluster_max','—'))}|")
            if r.get('status')=='complete':
                assert len(r['rows'])==50
                completed[ds][m]=r['rows'];allrows.extend(dict(dataset=ds,method=m,**row) for row in r['rows'])
        if not completed[ds]:continue
        for key,name,xlabel,ylabel in [
            ('scan','COVERAGE_SCAN','Candidate coverage@10','Mean scanned vectors per query'),
            ('clusters','COVERAGE_CLUSTERS','Searched clusters','Candidate coverage@10')]:
            fig,axes=plt.subplots(1,2,figsize=(14,5))
            for ax,batch in zip(axes,(1000,10000)):
                for m,rows in completed[ds].items():
                    pts=sorted((r for r in rows if r['batch']==batch),key=lambda r:r['top_c'])
                    assert [p['top_c'] for p in pts]==BUDGETS
                    xx=[p['candidate_coverage'] if key=='scan' else p['top_c'] for p in pts]
                    yy=[p['scanned_mean'] if key=='scan' else p['candidate_coverage'] for p in pts]
                    ax.plot(xx,yy,'-o',ms=3,label=LABELS[m])
                ax.set(xlabel=xlabel,ylabel=ylabel,title=f'{ds} 1M, queries={batch}')
                ax.grid(alpha=.25);ax.legend(fontsize=8)
            pending=[m for m in METHODS if m not in completed[ds]]
            if pending:fig.suptitle('Partial results; pending: '+', '.join(pending))
            fig.tight_layout();fig.savefig(RUN/ds/f'{name}.png',dpi=180);plt.close(fig)
    lines+=['','## 相同搜索簇数（10K query）','',
            '|数据集|方法|top_c|覆盖率@10|Recall@10|平均扫描量|p95扫描量|',
            '|---|---|---:|---:|---:|---:|---:|']
    for r in allrows:
        if r['batch']==10000 and r['top_c'] in (32,48,96):
            lines.append(f"|{r['dataset']}|{LABELS[r['method']]}|{r['top_c']}|{r['candidate_coverage']:.6f}|{r['recall']:.6f}|{r['scanned_mean']:.1f}|{r['scanned_p95']:.1f}|")
    lines+=['','## T2I已有GPU分区的共同FP32重评','',
            'CPU/GPU表示分区训练来源；本表全部由同一FP32质量评估器运行，不表示查询运行速度。',
            '|GPU分区来源|状态|','|---|---|']
    for m in ('ordinary','spherical','anisotropic','balanced'):
        p=RUN/'T2I'/f'gpu_{m}.json'
        r=json.loads(p.read_text()) if p.exists() else {}
        lines.append(f"|{m}|{r.get('status','待完成')}|")
        if r.get('status')=='complete':allrows.extend(dict(dataset='T2I',method=f'gpu_{m}',**row) for row in r['rows'])
    dump(RUN/'ALL_POINTS.json',allrows)
    (RUN/'REPORT.md').write_text('\n'.join(lines)+'\n')
    if len(allrows)==700:
        assert len({(r['dataset'],r['method'],r['batch'],r['top_c']) for r in allrows})==700
        assert all(0<=r['recall']<=r['candidate_coverage']+1e-6<=1.000001
                   and 0<r['scanned_mean']<=1000000 and 0<r['scanned_p95']<=1000000 for r in allrows)
        locked=json.loads((RUN/'SOURCE_LOCK.json').read_text())
        for path,expected in locked['files'].items():assert digest(path)==expected,path
        dump(RUN/'FINAL_AUDIT.json',dict(status='passed',quality_points=700,
              unique_budgets=True,metric_ranges=True,source_hashes=True,
              full_outputs='Ignored cache; neighbors saved for every budget',
              qps_measured=False,training_repeats=1))

if __name__=='__main__':main()
